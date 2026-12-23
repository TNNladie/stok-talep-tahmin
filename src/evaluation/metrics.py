"""Hata ölçütleri: MAE, RMSE, WAPE, Bias, MASE ve 4 haftalık toplam WAPE (WAPE_4w)."""
import numpy as np
import pandas as pd


def _pair(y, p) -> tuple[np.ndarray, np.ndarray]:
    """İki diziyi float yapar ve NaN içeren çiftleri atar."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = ~(np.isnan(y) | np.isnan(p))
    return y[m], p[m]


def mae(y, p) -> float:
    """Ortalama mutlak hata."""
    y, p = _pair(y, p)
    return float(np.mean(np.abs(y - p))) if len(y) else float("nan")


def rmse(y, p) -> float:
    """Kök ortalama kare hata."""
    y, p = _pair(y, p)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan")


def wape(y, p) -> float:
    """100 * Σ|e| / Σy."""
    y, p = _pair(y, p)
    s = y.sum()
    return float(100 * np.abs(y - p).sum() / s) if len(y) and s > 0 else float("nan")


def mape(y, p) -> float:
    """Ortalama mutlak yüzde hata (%). Satışı 0 olan satırlarda tanımsızdır; yalnızca y > 0 satırları kullanılır."""
    y, p = _pair(y, p)
    m = y > 0
    return float(100 * np.mean(np.abs(y[m] - p[m]) / y[m])) if m.any() else float("nan")


def bias(y, p) -> float:
    """Σtahmin / Σgerçek (1 = yansız, >1 aşırı tahmin)."""
    y, p = _pair(y, p)
    s = y.sum()
    return float(p.sum() / s) if len(y) and s > 0 else float("nan")


def mase(y, p, scale) -> float:
    """Satır bazlı ölçekli hata: scale>0 olan satırlarda mean(|e|/scale)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    s = np.asarray(scale, float)
    m = ~(np.isnan(y) | np.isnan(p) | np.isnan(s)) & (s > 0)
    return float(np.mean(np.abs(y[m] - p[m]) / s[m])) if m.any() else float("nan")


def summarize(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """y, pred, scale sütunlu tahmin tablosundan gruplara göre ölçütleri hesaplar."""
    rows = []
    for key, g in df.groupby(group_cols, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(group_cols, key))
        rec.update(
            MAE=mae(g["y"], g["pred"]),
            RMSE=rmse(g["y"], g["pred"]),
            WAPE=wape(g["y"], g["pred"]),
            Bias=bias(g["y"], g["pred"]),
            MASE=mase(g["y"], g["pred"], g["scale"]),
        )
        rows.append(rec)
    return pd.DataFrame(rows, columns=[*group_cols, "MAE", "RMSE", "WAPE", "Bias", "MASE"])


def total_wape(df: pd.DataFrame) -> float:
    """4 haftalık toplam hata (WAPE_4w): (model, origin, item_id) başına ufuk toplamları üzerinden WAPE."""
    keys = [c for c in ["model", "origin", "item_id"] if c in df.columns]
    g = df.dropna(subset=["y", "pred"]).groupby(keys)[["y", "pred"]].sum()
    s = g["y"].sum()
    return float(100 * (g["y"] - g["pred"]).abs().sum() / s) if s > 0 else float("nan")
