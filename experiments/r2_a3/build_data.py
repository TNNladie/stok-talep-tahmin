import sys, time
sys.path.insert(0, "/home/claude/stok-talep-tahmin")
import pandas as pd, numpy as np
from src.data.clean import clean_online_retail
raw = pd.read_parquet("data/raw/online_retail_ii.parquet")
ref = pd.read_parquet("data/processed/daily.parquet")
for N in (150, 300, 500):
    t=time.time()
    d = clean_online_retail(raw, "United Kingdom", top_n=N)
    d.to_parquet(f"experiments/r2_a3/daily_top{N}.parquet")
    items = ref["item_id"].unique()
    a = d[d.item_id.isin(items)].sort_values(["item_id","date"]).reset_index(drop=True)
    b = ref.sort_values(["item_id","date"]).reset_index(drop=True)
    cols = ["item_id","date","qty","price","is_open"]
    same = a.shape==b.shape and all(np.allclose(a[c],b[c]) if a[c].dtype.kind in "fi" else (a[c].values==b[c].values).all() for c in cols)
    print(N, d.shape, d.item_id.nunique(), "ilk50 esit:", same, a.shape, b.shape, "is_open tum urunlerde ayni:", d.groupby("date")["is_open"].nunique().max()==1, round(time.time()-t,1), "s")
