"""r2_a4 ortak kütüphane: önbellekli günlük model tahminleri (cutoff bazında)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.harness import (CFG, H, load_daily, cutoffs, make_feat, lgbm_params, evaluate, show)  # noqa
from src.evaluation.backtest import train_matrix, clip_target  # noqa
from src.features.build import feature_columns  # noqa
from src.models.ml import SeedBag, make_model, time_weights  # noqa
from src.models.baselines import open_median_level  # noqa

CACHE = Path(__file__).parent / "cache"
CACHE.mkdir(exist_ok=True)


def mask_future(daily: pd.DataFrame, cut) -> pd.DataFrame:
    """harness.evaluate'in predict_fn'e verdiği tabloyla aynı: cut sonrası qty/price NaN."""
    hist = daily[daily["date"] <= cut]
    fut = daily[(daily["date"] > cut) & (daily["date"] <= cut + pd.Timedelta(days=H))]
    return pd.concat([hist, fut.assign(qty=np.nan, price=np.nan)], ignore_index=True)


def _key(name, cut):
    return CACHE / f"{name}_{pd.Timestamp(cut).date()}.parquet"


def daily_pred(df, cut, name, objective="tweedie", power=None, clip_q=0.99, seeds=(42,), half_life=180):
    """Ortalama/medyan hedefli LightGBM (torba ort.) ham tahmini (is_open ile çarpılmış). Önbellekli."""
    f = _key(name, cut)
    if f.exists():
        return pd.read_parquet(f)
    feat = make_feat(df)
    cols = feature_columns(feat)
    train = train_matrix(feat, cut)
    test = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=H))]
    p = dict(lgbm_params())
    p["objective"] = objective
    if objective == "tweedie":
        p["tweedie_variance_power"] = power
    else:
        p.pop("tweedie_variance_power", None)
    y = clip_target(train, clip_q)
    w = time_weights(train["date"], half_life)
    bag = SeedBag("lightgbm", p, seeds)
    bag.fit(train[cols].fillna(0), y, sample_weight=w)
    pred = np.clip(bag.predict(test[cols].fillna(0)), 0, None) * test["is_open"].to_numpy()
    out = pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values, "pred": pred})
    out.to_parquet(f)
    return out


def median_level(df, cut):
    hist = df[df["date"] <= cut]
    return open_median_level(hist, 28)


def calendar(df, cut):
    return df[(df["date"] > cut) & (df["date"] <= cut + pd.Timedelta(days=H))][["item_id", "date", "is_open"]]


def blend_median(bag: pd.DataFrame, df, cut, w):
    t = bag.merge(calendar(df, cut), on=["item_id", "date"])
    med = t["item_id"].map(median_level(df, cut)).fillna(0).to_numpy()
    t["pred"] = ((1 - w) * t["pred"] + w * med) * t["is_open"]
    return t[["item_id", "date", "pred"]]


def fold_eval(daily, fn, split, name):
    return evaluate(daily, fn, split, name)
