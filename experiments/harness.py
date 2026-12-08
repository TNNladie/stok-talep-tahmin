"""Ortak deney düzeneği — tüm ajanlar aynı katlarla, aynı metrikle ölçer.

Kural: model/öznitelik SEÇİMİ yalnızca `split="val"` (doğrulama katları: 2011-06-24, 07-22, 08-19)
ile yapılır. `split="test"` (2011-09-16, 10-14, 11-11) sadece seçilen son aday için çalıştırılır.

Kullanım:
    from experiments.harness import load_daily, evaluate, baseline_predict
    daily = load_daily()
    print(evaluate(daily, baseline_predict, "val"))

predict_fn(daily, cutoff, horizon) -> DataFrame[item_id, date, pred]
  * daily: tüm günlük tablo (item_id, date, qty, price, is_open). Fonksiyon cutoff'tan SONRAKİ qty
    değerlerini KULLANMAMALI (sızıntı). is_open gelecekte bilinir kabul edilir (mağaza takvimi).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.evaluation.backtest import clip_target, fold_cutoffs, train_matrix  # noqa: E402
from src.evaluation.metrics import all_metrics  # noqa: E402
from src.features.build import add_features, feature_columns  # noqa: E402
from src.models.ml import make_model  # noqa: E402

CFG = load_config()
H = CFG["forecast"]["horizon"]
N_FOLDS = CFG["forecast"]["n_folds"]
N_JOBS = int(os.environ.get("EXP_N_JOBS", "1"))   # 2 çekirdek paylaşılıyor


def load_daily() -> pd.DataFrame:
    return pd.read_parquet(ROOT / CFG["data"]["processed_path"])


def cutoffs(daily: pd.DataFrame, split: str) -> list[pd.Timestamp]:
    offset = N_FOLDS if split == "val" else 0
    return fold_cutoffs(daily["date"], H, N_FOLDS, offset)


def evaluate(daily: pd.DataFrame, predict_fn, split: str = "val", name: str = "") -> dict:
    """Katlar üzerinde MAE/WAPE ortalaması + kat bazında MAE."""
    t0 = time.time()
    rows, fold_mae, all_preds = [], [], []
    for i, cut in enumerate(cutoffs(daily, split)):
        hist = daily[daily["date"] <= cut].copy()
        fut = daily[(daily["date"] > cut) & (daily["date"] <= cut + pd.Timedelta(days=H))]
        # predict_fn'e geleceğin qty'si verilmez: yalnızca takvim (is_open) ve anahtarlar
        fut_in = fut.drop(columns=["qty"]).assign(qty=np.nan, price=np.nan)
        pred = predict_fn(pd.concat([hist, fut_in], ignore_index=True), cut, H)
        m = fut[["item_id", "date", "qty"]].merge(pred[["item_id", "date", "pred"]], on=["item_id", "date"], how="left")
        assert m["pred"].notna().all(), "Eksik tahmin var"
        met = all_metrics(m["qty"], m["pred"])
        # Stok kararı için: ürün başına 28 günlük TOPLAM talep tahmininin hatası
        tot = m.groupby("item_id")[["qty", "pred"]].sum()
        met["WAPE_28g"] = float((tot["qty"] - tot["pred"]).abs().sum() / tot["qty"].sum() * 100)
        rows.append(met)
        fold_mae.append(round(met["MAE"], 3))
        m["fold"] = i
        all_preds.append(m)
    res = pd.DataFrame(rows).mean().round(3).to_dict()
    res.update({"name": name, "split": split, "fold_MAE": fold_mae, "sec": round(time.time() - t0, 1)})
    res["_preds"] = pd.concat(all_preds, ignore_index=True)
    return res


def show(res: dict) -> str:
    return (f"[{res['split']}] {res['name']:<40} MAE={res['MAE']:.3f}  WAPE={res['WAPE']:.2f}  "
            f"Bias={res['Bias']:.3f}  WAPE_28g={res['WAPE_28g']:.2f}  folds={res['fold_MAE']}  ({res['sec']}s)")


# ---------- Referans: projedeki mevcut final LightGBM (ayarlı) ----------
def lgbm_params() -> dict:
    p = dict(CFG["models"]["lightgbm"])
    p["n_jobs"] = N_JOBS
    return p


def make_feat(df: pd.DataFrame) -> pd.DataFrame:
    fc = CFG["forecast"]
    return add_features(df, fc["lags"], fc["rolling_windows"], H)


def fit_predict_lgbm(feat: pd.DataFrame, cut, horizon, params=None, cols=None, clip_q="cfg",
                     sample_weight=None, model_name="lightgbm"):
    """feat: add_features çıktısı (gelecek satırlar dahil). Tahmin DataFrame'i döner."""
    cols = cols or feature_columns(feat)
    train = train_matrix(feat, cut)
    test = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=horizon))]
    q = CFG["forecast"].get("target_clip_quantile") if clip_q == "cfg" else clip_q
    y = clip_target(train, q)
    m = make_model(model_name, params if params is not None else lgbm_params())
    w = sample_weight(train) if callable(sample_weight) else None
    m.fit(train[cols].fillna(0), y, sample_weight=w)
    pred = np.clip(m.predict(test[cols].fillna(0)), 0, None) * test["is_open"].to_numpy()
    return pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values, "pred": pred})


def baseline_predict(df, cut, horizon):
    return fit_predict_lgbm(make_feat(df), cut, horizon)


def final_predict(df, cut, horizon):
    """Projedeki MEVCUT final model (configs: ensemble = 5 tohumlu LightGBM×0.6 + açık gün medyanı×0.4)."""
    from src.evaluation.backtest import run_ml
    p = run_ml(make_feat(df), cut, horizon, CFG["models"], ["ensemble"], CFG["forecast"].get("target_clip_quantile"), CFG)
    return p[["item_id", "date", "pred"]]


def ma28_predict(df, cut, horizon):
    hist = df[df["date"] <= cut]
    lvl = hist.sort_values("date").groupby("item_id")["qty"].apply(lambda s: s.tail(28).mean())
    fut = df[df["date"] > cut][["item_id", "date"]].copy()
    fut["pred"] = fut["item_id"].map(lvl).to_numpy()
    return fut


if __name__ == "__main__":
    d = load_daily()
    for split in ("val", "test"):
        print(show(evaluate(d, ma28_predict, split, "MA-28")))
        print(show(evaluate(d, final_predict, split, "Ensemble (mevcut final)")))
