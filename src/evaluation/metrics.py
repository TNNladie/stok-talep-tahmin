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


def wape_week_store(df: pd.DataFrame, y: str = "y", pred: str = "pred", date: str = "date", block_days: int = 7) -> float:
    """Mağaza toplamı haftalık WAPE'si (WEEK_STORE_WAPE): tüm ürünlerin toplamı, penceredeki ilk günden başlayan
    7 günlük bloklar (28 günde 4 blok) için Σ|y−p| / Σy × 100.

    df tek bir katın (kesim+1'den başlayan tek ufuk penceresi) günlük satırlarını içermelidir; katlı tablolarda kat
    bazında çağırıp ortalayın. Tek haftanın mağaza toplamı gürültülüdür (EDA: gürültü tabanı ~%22-29); bu ölçüt
    "tahmin gerçek seviyeye yaklaştı mı" sorusuna yanlılıktan bağımsız ikinci bir bakıştır."""
    blk = (df[date] - df[date].min()).dt.days // block_days
    wk = df.groupby(blk)[[y, pred]].sum()
    s = wk[y].sum()
    return float((wk[y] - wk[pred]).abs().sum() / s * 100) if s > 0 else float("nan")
