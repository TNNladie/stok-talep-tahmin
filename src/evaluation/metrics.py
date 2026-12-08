"""MAE, RMSE, MAPE (yalnızca y>0), WAPE, Bias (toplam tahmin / toplam gerçek) ve ufuk toplamı WAPE'si."""
import numpy as np
import pandas as pd


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y > 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100) if m.any() else float("nan")


def wape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / y.sum() * 100) if y.sum() > 0 else float("nan")


def bias(y, p):
    """Toplam tahmin / toplam gerçek. 1 = yansız, <1 = düşük tahmin (stok planlamasında stoksuzluk riski)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(p.sum() / y.sum()) if y.sum() > 0 else float("nan")


def all_metrics(y, p) -> dict:
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "MAPE": mape(y, p), "WAPE": wape(y, p), "Bias": bias(y, p)}


def wape_total(df: pd.DataFrame, y: str = "y", pred: str = "pred", item: str = "item_id") -> float:
    """Ürün başına ufuk toplamı WAPE'si (WAPE_28g): Σ|Σy − Σp| / ΣΣy × 100.

    df tek bir katın (tek ufuk penceresinin) günlük satırlarını içermelidir; katlı tablolarda kat bazında
    çağırıp ortalayın. Stok kararı ürün başına tedarik süresi toplamına dayandığından günlük WAPE'den
    farklı olarak gün içi dalgalanmayı değil toplam talep hatasını ölçer."""
    tot = df.groupby(item)[[y, pred]].sum()
    s = tot[y].sum()
    return float((tot[y] - tot[pred]).abs().sum() / s * 100) if s > 0 else float("nan")
