# ruff: noqa: E702, E501
"""EDA a-c: haftalık mağaza toplamı, talep bileşenleri, ürün düzeyi."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
pd.set_option("display.width", 200)

d = pd.read_parquet(ROOT / "data/processed/daily.parquet")
L = pd.read_parquet(ROOT / "experiments/r2_a2/lines.parquet")
raw = pd.read_parquet(ROOT / "data/raw/online_retail_ii.parquet")
items = d.item_id.unique()

print("=== a. haftalik ===")
tot = d.groupby("date")["qty"].sum()
wk = tot.resample("W-FRI", label="right", closed="right").sum()  # haftalar cuma biter
print(wk.describe())
tot_m = tot.resample("MS").sum()
print(tot_m)
for y in (2010, 2011):
    s = tot[(tot.index >= f"{y}-07-01") & (tot.index < f"{y+1}-01-01")]
    q3 = tot[f"{y}-07-01":f"{y}-09-30"].sum(); q4 = tot[f"{y}-10-01":f"{y}-12-09"].sum()
    q4m = tot[f"{y}-10-01":f"{y}-12-09"]
    print(y, "Q3", q3, "Q4(1Oct-9Dec)", q4)
# esit sure: 1 Eki-9 Ara vs 1 Tem-8 Eyl (70 gun)
for y in (2010, 2011):
    a = tot[f"{y}-07-01":f"{y}-09-08"].sum(); b = tot[f"{y}-10-01":f"{y}-12-09"].sum()
    print(y, "70g Tem1-Eyl8", a, "70g Eki1-Ara9", b, "oran", b/a)
    a = tot[f"{y}-07-01":f"{y}-09-30"].sum(); b = tot[f"{y}-10-01":f"{y}-12-31"].sum() if y == 2010 else np.nan
    print(y, "Q3 tam", a, "Q4 tam", b, b/a)
# yillik buyume: 2010-12-01..2011-12-09 vs 2009-12-01..2010-12-09
pr = tot["2009-12-01":"2010-12-09"].sum(); cu = tot["2010-12-01":"2011-12-09"].sum()
print("YoY 12m", pr, cu, cu/pr)
for per in [("01-01","03-31"),("04-01","06-30"),("07-01","09-30"),("10-01","12-09")]:
    a = tot[f"2010-{per[0]}":f"2010-{per[1]}"].sum(); b = tot[f"2011-{per[0]}":f"2011-{per[1]}"].sum()
    print(per, a, b, b/a)
# is gunu bazli
op = d.drop_duplicates("date").set_index("date")["is_open"]
print("acik gun sayisi 2010:", op["2010"].sum(), "2011:", op["2011"].sum())
for y in (2010, 2011):
    q = tot[f"{y}-10-01":f"{y}-12-09"]; o = op[f"{y}-10-01":f"{y}-12-09"]
    print(y, "Q4 acik gun", o.sum(), "gunluk ort acik", q.sum()/o.sum())
    q = tot[f"{y}-07-01":f"{y}-09-30"]; o = op[f"{y}-07-01":f"{y}-09-30"]
    print(y, "Q3 acik gun", o.sum(), "gunluk ort acik", q.sum()/o.sum())
# 4 haftalik (28g) blok toplamlari
wk28 = tot["2010-01-01":].resample("28D").sum()
# karsilastirma: ayni hafta (ISO) 2010 vs 2011
tt = tot.to_frame("q"); iso = tt.index.isocalendar()
tt["y"] = iso.year.values; tt["w"] = iso.week.values
pv = tt.groupby(["y", "w"])["q"].sum().unstack(0)
print(pv.loc[36:50])
print("ISO hafta 36-49 toplam:", pv.loc[36:49].sum())
print("Q4 pazartesi-cuma haftalik 2011 son 10 hafta:"); print(wk.tail(12))

print("=== b. bilesenler ===")
print(len(L), "kalem; musteri-siz oran", L.customer_id.isna().mean())
q = L["qty"]
print(q.describe(percentiles=[.5,.75,.9,.95,.99,.999]))
Ls = L.sort_values("qty", ascending=False)
cs = Ls["qty"].cumsum() / q.sum()
for p in (0.001, 0.01, 0.05, 0.10, 0.20):
    n = int(len(L)*p); print(f"ilk %{p*100:g} kalem ({n}) hacim payi:", round(cs.iloc[n-1], 3), "esik qty>=", Ls["qty"].iloc[n-1])
for thr in (50, 100, 200, 500, 1000):
    m = q >= thr; print(f"qty>={thr}: kalem %{m.mean()*100:.2f}, hacim %{q[m].sum()/q.sum()*100:.1f}")
# fatura bazli
inv = L.groupby("invoice").agg(qty=("qty","sum"), cust=("customer_id","first"), n=("item_id","size"))
print("fatura", len(inv), inv.qty.describe(percentiles=[.5,.9,.99]))
# musteri yogunlugu
c = L.dropna(subset=["customer_id"]).groupby("customer_id")["qty"].sum().sort_values(ascending=False)
print("musteri sayisi", len(c), "kayitli hacim payi", c.sum()/q.sum())
for k in (1, 5, 10, 20, 50, 100):
    print(f"ilk {k} musteri: toplam hacmin %{c.iloc[:k].sum()/q.sum()*100:.1f}; kayitli hacmin %{c.iloc[:k].sum()/c.sum()*100:.1f}")
big = L[L.qty >= 200]
cb = big.dropna(subset=["customer_id"]).groupby("customer_id")["qty"].sum().sort_values(ascending=False)
print("buyuk kalem (>=200):", len(big), "hacim", big.qty.sum(), "musteri", len(cb))
for k in (10, 50):
    print(f"buyuk kalemlerde ilk {k} musteri: %{cb.iloc[:k].sum()/big.qty.sum()*100:.1f}")
# yillik: ilk 10 musterinin 2010 vs 2011 payi
for y in (2010, 2011):
    Ly = L[L.date.dt.year == y]; cy = Ly.dropna(subset=["customer_id"]).groupby("customer_id")["qty"].sum().sort_values(ascending=False)
    print(y, "ilk10 pay", cy.iloc[:10].sum()/Ly.qty.sum(), "ilk50", cy.iloc[:50].sum()/Ly.qty.sum())
# Q4 2011 vs Q3 2011 musteri katkisi
top10 = c.index[:10]
print("ilk10 musteri aylik hacim:")
mm = L[L.customer_id.isin(top10)].groupby(L.date.dt.to_period("M"))["qty"].sum()
al = L.groupby(L.date.dt.to_period("M"))["qty"].sum()
print(pd.DataFrame({"top10": mm, "tum": al, "pay": mm/al}).round(3))
# tekrar eden buyuk musteriler: siparis (fatura) araliklari
ci = L.dropna(subset=["customer_id"]).groupby(["customer_id", "invoice"]).agg(date=("date","first"), qty=("qty","sum")).reset_index()
rows = []
for cid in c.index[:20]:
    g = ci[ci.customer_id == cid].sort_values("date")
    dd = g.date.diff().dt.days.dropna()
    rows.append(dict(cid=int(cid), vol=c[cid], n_inv=len(g), med_gap=dd.median(), mean_gap=dd.mean(), cv=dd.std()/dd.mean() if len(dd)>1 and dd.mean()>0 else np.nan,
                     first=g.date.min().date(), last=g.date.max().date()))
rt = pd.DataFrame(rows); print(rt.round(2))
print("ilk 20 musteride gap CV medyan:", rt.cv.median(), " (Poisson=1, duzenli<0.5)")
# toptan musteri aktiflik: 2011Q4 acik mi
act = L.groupby("customer_id").agg(first=("date","min"), last=("date","max"))
print("ilk50 musteriden 2011-09'dan sonra aktif olan:", (act.loc[c.index[:50], "last"] >= "2011-09-01").sum())
print("ilk50 musteriden 2010'da ilk gorulen:", (act.loc[c.index[:50], "first"] < "2011-01-01").sum())
