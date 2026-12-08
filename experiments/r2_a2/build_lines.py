"""Fatura-kalemi düzeyinde temiz tablo (clean.py fonksiyonları monkeypatch ile yeniden kullanılır)."""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.data import clean
from experiments.harness import load_daily, CFG

raw = pd.read_parquet(ROOT / "data/raw/online_retail_ii.parquet")
cap = {}
orig = clean._match_cancellations
def wrap(df, w=clean.CANCEL_WINDOW_DAYS):
    out = orig(df, w); cap["lines"] = out.copy(); return out
clean._match_cancellations = wrap
daily_new = clean.clean_online_retail(raw, CFG["data"]["country"], CFG["data"]["top_n_items"])
clean._match_cancellations = orig
L = cap["lines"]
L = L[(L["qty"] > 0) & (L["price"] > 0) & (L["country"] == CFG["data"]["country"])]
L = L[L["item_id"].isin(daily_new["item_id"].unique())]
L = L[["invoice", "item_id", "customer_id", "ts", "date", "qty", "price"]].reset_index(drop=True)
L.to_parquet(Path(__file__).parent / "lines.parquet")
d = load_daily()
a = L.groupby(["item_id", "date"])["qty"].sum().rename("q2").reset_index()
m = d.merge(a, on=["item_id", "date"], how="left").fillna({"q2": 0})
print(len(L), "satir; max |fark| =", (m["qty"] - m["q2"]).abs().max(), "; toplam", d.qty.sum(), L.qty.sum())
print(L.customer_id.isna().mean(), L.dtypes)
