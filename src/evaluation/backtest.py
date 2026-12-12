"""Yuvarlanan origin geriye dönük test: sızıntısız tahmin ve değerlendirme.

Forecaster sözleşmesi: ``fit_predict(history, future) -> np.ndarray | pd.Series``
  history: week <= origin olan tüm satırlar (tüm sütunlar)
  future : origin+1..origin+H haftaları için yalnızca item_id, week, h sütunları
  dönüş  : future satırlarıyla aynı sırada tahminler
"""
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.evaluation.metrics import summarize, total_wape, wape

Forecaster = Callable[[pd.DataFrame, pd.DataFrame], "np.ndarray | pd.Series"]


def origins_from_config(weeks: pd.Series, periods: list[dict], horizon: int, step: int) -> list[pd.Timestamp]:
    """Her {start,end} aralığındaki (uçlar dahil) origin'leri döndürür; origin+horizon haftası veride olmalı."""
    all_weeks = pd.DatetimeIndex(pd.Series(weeks).drop_duplicates().sort_values())
    last = all_weeks.max()
    out: list[pd.Timestamp] = []
    for p in periods:
        start, end = pd.Timestamp(p["start"]), pd.Timestamp(p["end"])
        cand = all_weeks[(all_weeks >= start) & (all_weeks <= end)][::step]
        out += [pd.Timestamp(o) for o in cand if o + pd.Timedelta(weeks=horizon) <= last]
    return sorted(set(out))


def _naive_scale(history: pd.DataFrame) -> pd.Series:
    """Ürün başına 1 adım naive tahminin örneklem içi MAE'si (0 ise ortalama talep, o da 0 ise 1)."""
    h = history.sort_values(["item_id", "week"])
    d = h.groupby("item_id")["qty"].diff().abs()
    sc = d.groupby(h["item_id"]).mean()
    mean_q = h.groupby("item_id")["qty"].mean()
    sc = sc.where(sc > 0, mean_q)
    return sc.where(sc > 0, 1.0).fillna(1.0)


def run_backtest(
    weekly: pd.DataFrame, forecasters: dict[str, Forecaster], origins: list[pd.Timestamp], horizon: int
) -> pd.DataFrame:
    """Her origin ve model için tahmin üretir; uzun biçimli tablo döndürür.

    Sütunlar: model, origin, item_id, week, h, y, pred, scale.
    """
    w = weekly.sort_values(["item_id", "week"]).reset_index(drop=True)
    truth = w.set_index(["item_id", "week"])["qty"]
    frames = []
    for origin in origins:
        origin = pd.Timestamp(origin)
        history = w[w["week"] <= origin]
        assert history["week"].max() == origin, f"history son haftası {history['week'].max()} != origin {origin}"
        assert not (history["week"] > origin).any()
        items = history["item_id"].unique()
        hs = np.arange(1, horizon + 1)
        future = pd.DataFrame(
            {
                "item_id": np.repeat(items, horizon),
                "h": np.tile(hs, len(items)),
            }
        )
        future["week"] = origin + pd.to_timedelta(future["h"] * 7, unit="D")
        future = future[["item_id", "week", "h"]]
        y = truth.reindex(pd.MultiIndex.from_frame(future[["item_id", "week"]])).to_numpy()
        scale = future["item_id"].map(_naive_scale(history)).to_numpy()
        for name, fn in forecasters.items():
            pred = np.asarray(fn(history, future.copy()), dtype=float)
            assert len(pred) == len(future), f"{name}: tahmin uzunluğu {len(pred)} != {len(future)}"
            fr = future.copy()
            fr.insert(0, "origin", origin)
            fr.insert(0, "model", name)
            fr["y"] = y
            fr["pred"] = np.clip(np.nan_to_num(pred, nan=0.0), 0, None)
            fr["scale"] = scale
            frames.append(fr)
    return pd.concat(frames, ignore_index=True)


def evaluate(preds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Genel, ufka göre ve origin'e göre özet tablolar."""
    overall = summarize(preds, ["model"])
    t4 = {m: total_wape(g) for m, g in preds.groupby("model")}
    overall["WAPE_4w"] = overall["model"].map(t4)
    overall = overall.sort_values("WAPE").reset_index(drop=True)
    by_h = summarize(preds, ["model", "h"])[["model", "h", "WAPE", "MASE"]]
    by_origin = preds.groupby(["model", "origin"]).apply(lambda g: wape(g["y"], g["pred"]), include_groups=False)
    by_origin = by_origin.rename("WAPE").reset_index()
    return {"overall": overall, "by_h": by_h, "by_origin": by_origin}
