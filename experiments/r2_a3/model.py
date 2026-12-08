"""Genişletilmiş ürün kümesiyle (global model) eğitilen LightGBM + açık gün medyanı harmanı.

predict(df, cut, horizon)            -> 0.6*LightGBM + 0.4*medyan(son 28 açık gün), kapalı gün 0
predict_lgbm_only(df, cut, horizon)  -> yalnızca LightGBM (harmansız)

df: harness.evaluate'in verdiği 50 ürünlük tablo; yalnızca ürün listesi için kullanılır.
Eğitim tablosu experiments/r2_a3/daily_top{N}.parquet'ten okunur, cut'tan sonraki qty/price NaN yapılır.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.harness import CFG, lgbm_params, make_feat  # noqa: E402
from src.evaluation.backtest import clip_target, train_matrix  # noqa: E402
from src.features.build import feature_columns  # noqa: E402
from src.models.baselines import open_median_level  # noqa: E402
from src.models.ml import make_model, time_weights  # noqa: E402

HERE = Path(__file__).resolve().parent
# Seçilen varyant (SONUC.md). Deney betiği bunu VARIANT ile geçersiz kılar.
DEFAULT = dict(N=150, scale=False, cat=False, w50=5.0, seeds=(42,))
HALF_LIFE = 180
MEDIAN_W = 0.4
CLIP_Q = CFG["forecast"].get("target_clip_quantile")

_wide: dict[int, pd.DataFrame] = {}
_feat: dict[tuple, pd.DataFrame] = {}
_cache: dict[tuple, pd.DataFrame] = {}


def _load(N: int) -> pd.DataFrame:
    if N not in _wide:
        _wide[N] = pd.read_parquet(HERE / f"daily_top{N}.parquet")
    return _wide[N]


def _features(N: int, cut: pd.Timestamp, horizon: int) -> pd.DataFrame:
    key = (N, cut)
    if key not in _feat:
        if len(_feat) > 3:
            _feat.clear()
        d = _load(N)
        d = d[d["date"] <= cut + pd.Timedelta(days=horizon)].copy()
        fut = d["date"] > cut
        d.loc[fut, ["qty", "price"]] = np.nan          # sızıntı yok
        _feat[key] = make_feat(d)
    return _feat[key]


def fit_predict(df, cut, horizon, N=300, scale=False, cat=False, w50=1.0, seeds=(42,)) -> pd.DataFrame:
    """Dönüş: item_id, date, pred_lgbm, pred_blend (yalnızca df'teki ürünler için)."""
    key = (N, scale, cat, w50, tuple(seeds), pd.Timestamp(cut), tuple(sorted(df["item_id"].unique()))[:3])
    if key in _cache:
        return _cache[key]
    feat = _features(N, pd.Timestamp(cut), horizon)
    eval_items = set(df["item_id"].unique())
    cols = feature_columns(feat)
    train = train_matrix(feat, cut)
    test = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=horizon))]
    test = test[test["item_id"].isin(eval_items)]
    y = clip_target(train, CLIP_Q)
    w = time_weights(train["date"], HALF_LIFE)
    if w50 != 1.0:
        w = w * np.where(train["item_id"].isin(eval_items), w50, 1.0)
    if scale:
        sc = y.groupby(train["item_id"]).mean().clip(lower=1e-3)
        y = y / train["item_id"].map(sc)
    X, Xt = train[cols].fillna(0), test[cols].fillna(0)
    preds = []
    for s in seeds:
        m = make_model("lightgbm", lgbm_params())
        m.set_params(random_state=s)
        if cat:
            m.fit(X, y, sample_weight=w, categorical_feature=["item_code"])
        else:
            m.fit(X, y, sample_weight=w)
        preds.append(m.predict(Xt))
    p = np.clip(np.mean(preds, axis=0), 0, None)
    if scale:
        p = p * test["item_id"].map(sc).to_numpy()
    is_open = test["is_open"].to_numpy()
    hist = feat[(feat["date"] <= cut) & feat["item_id"].isin(eval_items)]
    med = test["item_id"].map(open_median_level(hist, 28)).fillna(0).to_numpy()
    out = pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values,
                        "pred_lgbm": p * is_open, "pred_blend": ((1 - MEDIAN_W) * p + MEDIAN_W * med) * is_open})
    _cache[key] = out
    return out


def predict(df, cut, horizon):
    o = fit_predict(df, cut, horizon, **DEFAULT)
    return o[["item_id", "date"]].assign(pred=o["pred_blend"].values)


def predict_lgbm_only(df, cut, horizon):
    o = fit_predict(df, cut, horizon, **DEFAULT)
    return o[["item_id", "date"]].assign(pred=o["pred_lgbm"].values)
