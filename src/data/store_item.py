"""Kaggle "Store Item Demand Forecasting" verisini proje haftalık şemasına dönüştürür (genelleme kontrolü, Sprint 8)."""
from pathlib import Path

import numpy as np
import pandas as pd

WEEKLY_COLUMNS = ["week", "item_id", "qty", "n_orders", "n_customers", "price", "store_qty", "store_open_days"]


def load_store_item(path: str | Path) -> pd.DataFrame:
    """train.csv dosyasını okur (date, store, item, sales); tarih sütunu datetime olur."""
    df = pd.read_csv(path, parse_dates=["date"])
    missing = {"date", "store", "item", "sales"} - set(df.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {sorted(missing)}")
    return df.sort_values(["store", "item", "date"]).reset_index(drop=True)


def to_weekly(df: pd.DataFrame, store: int | None = None) -> pd.DataFrame:
    """Günlük satışları haftalık şemaya (pazartesi başlangıçlı, yalnızca tam haftalar) çevirir.

    store verilirse yalnızca o mağaza kullanılır ve item_id = "I{item}" olur; verilmezse tüm mağazalar
    kullanılır ve item_id = "S{store}_I{item}" olur.

    Veride yalnızca satış adedi vardır; kalan sütunlar şu vekillerle üretilir:
      - n_orders: haftada satışı > 0 olan gün sayısı (sipariş vekili)
      - n_customers: n_orders ile aynı (müşteri bilgisi yok; vekil)
      - price: fiyat bilgisi yok, sabit 1.0
      - store_qty: aynı mağazadaki tüm serilerin o haftaki toplam satışı
      - store_open_days: mağazada herhangi bir satış olan gün sayısı
    """
    d = df[["date", "store", "item", "sales"]].copy()
    if store is not None:
        d = d[d["store"] == store]
    if d.empty:
        return pd.DataFrame(columns=WEEKLY_COLUMNS)
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    first, last = d["date"].min(), d["date"].max()
    d["week"] = d["date"] - pd.to_timedelta(d["date"].dt.weekday, unit="D")
    # Tam hafta: pazartesi ve pazar günleri veri aralığı içinde
    d = d[(d["week"] >= first) & (d["week"] + pd.Timedelta(days=6) <= last)]
    if d.empty:
        return pd.DataFrame(columns=WEEKLY_COLUMNS)
    if store is None:
        d["item_id"] = "S" + d["store"].astype(str) + "_I" + d["item"].astype(str)
    else:
        d["item_id"] = "I" + d["item"].astype(str)
    d["pos"] = (d["sales"] > 0).astype(int)
    g = d.groupby(["item_id", "store", "week"], as_index=False).agg(qty=("sales", "sum"), n_orders=("pos", "sum"))
    # Eksik (ürün, hafta) hücrelerini 0 ile doldur
    weeks = pd.date_range(g["week"].min(), g["week"].max(), freq="W-MON")
    keys = g[["item_id", "store"]].drop_duplicates()
    grid = keys.merge(pd.DataFrame({"week": weeks}), how="cross")
    g = grid.merge(g, on=["item_id", "store", "week"], how="left").fillna({"qty": 0, "n_orders": 0})
    # Mağaza günlük toplamı: herhangi bir satış olan gün sayısı
    daily = d.groupby(["store", "date", "week"], as_index=False)["sales"].sum()
    open_days = daily[daily["sales"] > 0].groupby(["store", "week"]).size().rename("store_open_days").reset_index()
    store_qty = g.groupby(["store", "week"])["qty"].sum().rename("store_qty").reset_index()
    g = g.merge(store_qty, on=["store", "week"], how="left").merge(open_days, on=["store", "week"], how="left")
    g["store_open_days"] = g["store_open_days"].fillna(0).astype(int)
    g["qty"] = g["qty"].astype(float)
    g["n_orders"] = g["n_orders"].astype(int)
    g["n_customers"] = g["n_orders"]
    g["price"] = np.nan
    g["price"] = g["price"].fillna(1.0)
    return g[WEEKLY_COLUMNS].sort_values(["item_id", "week"]).reset_index(drop=True)
