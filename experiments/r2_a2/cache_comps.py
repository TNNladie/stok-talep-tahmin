"""Val/test katları için bileşen tahminlerini önbelleğe alır: python cache_comps.py <split> <comp>..."""
import sys, pickle, time
sys.path.insert(0, "/home/claude/stok-talep-tahmin")
import pandas as pd, numpy as np
from experiments.harness import load_daily, cutoffs, H
from experiments.r2_a2 import model as M
split, comps = sys.argv[1], sys.argv[2:]
CD = M.HERE / "cache"; CD.mkdir(exist_ok=True)
d = load_daily()
for cname in comps:
    t0 = time.time(); out = []
    for i, cut in enumerate(cutoffs(d, split)):
        hist = d[d["date"] <= cut]; fut = d[(d["date"] > cut) & (d["date"] <= cut + pd.Timedelta(days=H))]
        df = pd.concat([hist, fut.assign(qty=np.nan, price=np.nan)], ignore_index=True)
        if cname.startswith("lg"):      # lg_<qty|base>_<old|new>_s<nseeds>
            _, tgt, feat, ns = cname.split("_")
            r = M.lgbm_component(df, cut, H, tgt, feat == "new", tuple([42, 1, 2, 3, 4][:int(ns[1:])]))
        elif cname.startswith("md"):    # md_<qty|base>
            r = M.median_component(df, cut, H, cname.split("_")[1])
        elif cname.startswith("bx"):    # bx_<window>
            w = cname.split("_")[1]; r = M.bulk_expectation(cut, H, df, w if w == "avg" else int(w))
        r["fold"] = i; out.append(r)
    pd.concat(out).to_parquet(CD / f"{split}_{cname}.parquet")
    print(split, cname, round(time.time() - t0), "sn", flush=True)
