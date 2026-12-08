"""r2_a1: ufuk kovalı (horizon-bucketed) doğrudan tahmin.

Kesimden sonraki gün h için, h <= S olan en küçük kaydırma S'li öznitelik seti (add_features(horizon=S))
ile eğitilmiş ayrı LightGBM kullanılır. Eğitim satırları: tarih <= kesim (S kaydırması her satırı kendi
tarihinden S gün öncesine bağlar). Sızıntı: t=kesim+h için tüm öznitelikler qty[<= t-S] <= qty[<= kesim].
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.harness import CFG, lgbm_params  # noqa: E402
from src.evaluation.backtest import clip_target, train_matrix  # noqa: E402
from src.features.build import add_features, feature_columns  # noqa: E402
from src.models.baselines import open_median_level  # noqa: E402
from src.models.ml import SeedBag, make_model, time_weights  # noqa: E402

# ---- Seçilen varyantın sabitleri (SONUC.md'ye bakın) ----
SHIFTS = (7, 14, 21, 28)          # kova üst sınırları = öznitelik kaydırması S
TWEEDIE_POWER = 1.9
SEEDS = (42, 1, 2)
HALF_LIFE = 180
CLIP_Q = None                    # val: kırpmasız B4 hafifçe iyi (0.99 ile 36.390 -> kırpmasız 36.353, tek tohum)
MEDIAN_WEIGHT = 0.4               # 0 = yalnızca kova-LightGBM
MEDIAN_WINDOW = 28


def bucket_of(h: int, shifts) -> int:
    return next(s for s in shifts if h <= s)


def feats_for_shift(df: pd.DataFrame, S: int) -> pd.DataFrame:
    fc = CFG["forecast"]
    lags = [S, S + 7, S + 14, S + 28]
    return add_features(df, lags, fc["rolling_windows"], S)


def raw_predict(df, cut, horizon, shifts=SHIFTS, power=TWEEDIE_POWER, seeds=SEEDS, half_life=HALF_LIFE,
                clip_q=CLIP_Q) -> pd.DataFrame:
    """Kova-LightGBM ham tahmini (kapalı gün = 0), harman yok."""
    out = []
    prev = 0
    for S in shifts:
        lo, hi = prev + 1, min(S, horizon)
        prev = S
        if lo > horizon:
            break
        assert S >= hi, "sızıntı: kaydırma kova üst sınırından küçük"
        feat = feats_for_shift(df, S)
        cols = feature_columns(feat)
        train = train_matrix(feat, cut)
        d0 = pd.Timestamp(cut)
        test = feat[(feat["date"] > d0 + pd.Timedelta(days=lo - 1)) & (feat["date"] <= d0 + pd.Timedelta(days=hi))]
        assert (test["date"] - d0).dt.days.between(lo, hi).all()
        # gelecek günlerin qty'si NaN olmalı (evaluate bunu sağlar); eğitim yalnızca <= kesim
        assert train["date"].max() <= d0
        p = lgbm_params()
        p["tweedie_variance_power"] = power
        y = clip_target(train, clip_q)
        w = time_weights(train["date"], half_life)
        bag = SeedBag("lightgbm", p, seeds)
        bag.fit(train[cols].fillna(0), y, sample_weight=w)
        pr = np.clip(bag.predict(test[cols].fillna(0)), 0, None) * test["is_open"].to_numpy()
        out.append(pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values, "pred": pr}))
    return pd.concat(out, ignore_index=True)


def blend(df, cut, raw: pd.DataFrame, w=MEDIAN_WEIGHT, window=MEDIAN_WINDOW) -> pd.DataFrame:
    hist = df[df["date"] <= cut]
    med = raw["item_id"].map(open_median_level(hist, window)).fillna(0).to_numpy()
    op = raw.merge(df[["item_id", "date", "is_open"]], on=["item_id", "date"], how="left")["is_open"].fillna(1).to_numpy()
    out = raw.copy()
    out["pred"] = ((1 - w) * raw["pred"].to_numpy() + w * med) * op
    return out


def predict(df, cut, horizon) -> pd.DataFrame:
    raw = raw_predict(df, cut, horizon)
    return blend(df, cut, raw) if MEDIAN_WEIGHT > 0 else raw
