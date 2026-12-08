"""Ajan B (kayıp fonksiyonu & hiperparametre) ortak yardımcıları.

- Öznitelikler kat (cut) başına bir kez hesaplanır ve diske önbelleğe alınır (öznitelik seti DEĞİŞMEZ:
  harness.make_feat kullanılır).
- fit_predict: harness.fit_predict_lgbm ile aynı mantık + hedef dönüşümü (log1p), MAD kırpma,
  kapalı günleri çıkarma, ağırlık fonksiyonu seçenekleri.
- run(): harness.evaluate ile ölçer, sonucu results.jsonl'e ve tahminleri preds/ altına yazar,
  ölçek katsayısı (pred * s) taramasını tahminler üzerinden yeniden eğitmeden yapar.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.harness import (CFG, N_JOBS, evaluate, load_daily, make_feat, show)  # noqa: E402
from src.evaluation.backtest import train_matrix  # noqa: E402
from src.evaluation.metrics import all_metrics  # noqa: E402
from src.features.build import feature_columns  # noqa: E402
from src.models.ml import make_model  # noqa: E402

RESULTS = HERE / "results.jsonl"
PRED_DIR = HERE / "preds"
CACHE_DIR = HERE / "cache"
SCALES = np.round(np.arange(0.60, 1.201, 0.025), 3)

_FEAT: dict = {}


def get_feat(df: pd.DataFrame, cut) -> pd.DataFrame:
    key = pd.Timestamp(cut).strftime("%Y%m%d")
    if key in _FEAT:
        return _FEAT[key]
    p = CACHE_DIR / f"feat_{key}.pkl"
    if p.exists():
        _FEAT[key] = pickle.loads(p.read_bytes())
    else:
        _FEAT[key] = make_feat(df)
        p.write_bytes(pickle.dumps(_FEAT[key]))
    return _FEAT[key]


# ---------------- hedef kırpma ----------------
def clip_y(train: pd.DataFrame, clip) -> pd.Series:
    """clip: None | float (ürün bazında kantil) | ("mad", k): medyan + k*MAD (yalnızca qty>0 günler)."""
    y = train["qty"]
    if clip is None or clip == 0:
        return y
    if isinstance(clip, (tuple, list)) and clip[0] == "mad":
        k = float(clip[1])
        pos = train.loc[y > 0, ["item_id", "qty"]]
        med = pos.groupby("item_id")["qty"].median()
        mad = pos.groupby("item_id")["qty"].apply(lambda s: (s - s.median()).abs().median())
        cap = train["item_id"].map(med + k * 1.4826 * mad)
        return y.clip(upper=cap)
    cap = train.groupby("item_id")["qty"].transform(lambda s: s.quantile(float(clip)))
    return y.clip(upper=cap)


# ---------------- ağırlıklar ----------------
def make_weight(half_life=None, closed_w=1.0):
    """Zaman yarı ömrü (gün) + kapalı günlerin ağırlığı."""
    if half_life is None and closed_w == 1.0:
        return None

    def w(train):
        out = np.ones(len(train))
        if half_life:
            age = (train["date"].max() - train["date"]).dt.days.to_numpy()
            out *= 0.5 ** (age / half_life)
        if closed_w != 1.0:
            out *= np.where(train["is_open"].to_numpy() == 1, 1.0, closed_w)
        return out
    return w


# ---------------- eğit / tahmin ----------------
def fit_predict(feat, cut, horizon, params, model_name="lightgbm", clip=0.99, weight=None,
                drop_closed=False, transform=None, smear=False):
    cols = feature_columns(feat)
    train = train_matrix(feat, cut)
    if drop_closed:
        train = train[train["is_open"] == 1]
    test = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=horizon))]
    y = clip_y(train, clip)
    if transform == "log1p":
        y = np.log1p(y)
    m = make_model(model_name, params)
    w = weight(train) if callable(weight) else None
    Xtr = train[cols].fillna(0)
    m.fit(Xtr, y, sample_weight=w)
    raw = m.predict(test[cols].fillna(0))
    if transform == "log1p":
        if smear:   # Duan smearing: ortalama ölçekli geri dönüşüm
            res = y.to_numpy() - m.predict(Xtr)
            raw = np.expm1(raw) * np.mean(np.exp(res)) + (np.mean(np.exp(res)) - 1)
        else:
            raw = np.expm1(raw)
    pred = np.clip(raw, 0, None) * test["is_open"].to_numpy()
    return pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values, "pred": pred})


def scale_sweep(preds: pd.DataFrame, scales=SCALES) -> pd.DataFrame:
    rows = []
    for s in scales:
        mets = [all_metrics(g["qty"], g["pred"] * s) for _, g in preds.groupby("fold")]
        rows.append({"scale": float(s), "MAE": np.mean([m["MAE"] for m in mets]),
                     "WAPE": np.mean([m["WAPE"] for m in mets]),
                     "fold_MAE": [round(m["MAE"], 3) for m in mets]})
    return pd.DataFrame(rows)


def run(name, params, model_name="lightgbm", split="val", log=True, daily=None, **kw):
    daily = load_daily() if daily is None else daily
    params = dict(params)
    params.setdefault("n_jobs", N_JOBS)

    def pf(df, cut, h):
        return fit_predict(get_feat(df, cut), cut, h, params, model_name=model_name, **kw)

    res = evaluate(daily, pf, split, name)
    preds = res.pop("_preds")
    sw = scale_sweep(preds)
    best = sw.loc[sw["MAE"].idxmin()]
    res.update({"best_scale": best["scale"], "MAE_scaled": round(best["MAE"], 3),
                "WAPE_scaled": round(best["WAPE"], 3), "fold_MAE_scaled": best["fold_MAE"],
                "model": model_name, "params": params,
                "opts": {k: (list(v) if isinstance(v, tuple) else (None if callable(v) else v)) for k, v in kw.items()}})
    if log:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        preds.to_parquet(PRED_DIR / f"{split}__{safe}.parquet", index=False)
        with open(RESULTS, "a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in res.items()}, default=str, ensure_ascii=False) + "\n")
    print(show(res) + f"  | s*={res['best_scale']} MAE_s={res['MAE_scaled']} WAPE_s={res['WAPE_scaled']}", flush=True)
    return res


def base_params() -> dict:
    return dict(CFG["models"]["lightgbm"])
