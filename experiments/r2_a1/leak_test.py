"""Sızıntı testi: kesim sonrası qty'yi NaN yap -> kesim sonrası satırların öznitelikleri birebir aynı mı?"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.harness import load_daily, cutoffs
from experiments.r2_a1.model import feats_for_shift, SHIFTS
from src.features.build import feature_columns

d = load_daily()
res = []
for cut in cutoffs(d, "val"):
    full = d[d["date"] <= cut + pd.Timedelta(days=28)].copy()
    full.loc[full["date"] > cut, "price"] = np.nan          # evaluate() de gelecekte price'ı NaN verir
    nan = full.copy(); nan.loc[nan["date"] > cut, "qty"] = np.nan
    prev = 0
    for S in (7, 14, 21, 28):
        a = feats_for_shift(full, S); b = feats_for_shift(nan, S)
        cols = feature_columns(a)
        lo, hi = prev + 1, S; prev = S
        m = (a["date"] > cut + pd.Timedelta(days=lo - 1)) & (a["date"] <= cut + pd.Timedelta(days=hi))
        A = a.loc[m, cols].reset_index(drop=True); B = b.loc[m.reindex(b.index, fill_value=False) if False else (b["date"] > cut + pd.Timedelta(days=lo - 1)) & (b["date"] <= cut + pd.Timedelta(days=hi)), cols].reset_index(drop=True)
        ok = A.shape == B.shape and np.allclose(A.to_numpy(float), B.to_numpy(float), equal_nan=True)
        # kontrol: S-1 ile (ihlal) fark çıkmalı mı? -> negatif kontrol
        res.append((str(cut.date()), S, lo, hi, len(A), ok))
        print(res[-1], flush=True)
# negatif kontrol: h=7 satırı için S=6 kaydırma sızdırır
cut = cutoffs(d, "val")[0]
full = d[d["date"] <= cut + pd.Timedelta(days=28)].copy(); full.loc[full["date"] > cut, "price"] = np.nan; nan = full.copy(); nan.loc[nan["date"] > cut, "qty"] = np.nan
a = feats_for_shift(full, 6); b = feats_for_shift(nan, 6); cols = feature_columns(a)
m = lambda x: (x["date"] > cut) & (x["date"] <= cut + pd.Timedelta(days=7))
print("negatif kontrol (S=6, h<=7) eşit mi (False beklenir):", np.allclose(a.loc[m(a), cols].to_numpy(float), b.loc[m(b), cols].to_numpy(float), equal_nan=True))
assert all(r[-1] for r in res), "SIZINTI VAR"
print("TÜM KONTROLLER GEÇTİ")
