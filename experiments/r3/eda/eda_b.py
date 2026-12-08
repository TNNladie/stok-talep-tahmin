# ruff: noqa: E702, E501
"""EDA c-d: ürün düzeyi, diğer ülkeler."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
d = pd.read_parquet(ROOT / "data/processed/daily.parquet")
raw = pd.read_parquet(ROOT / "data/raw/online_retail_ii.parquet")

print("=== c. urun ===")
def per(a, b):
    return d[(d.date >= a) & (d.date <= b)].groupby("item_id")["qty"].sum()
q3_10, q4_10 = per("2010-07-01", "2010-09-08"), per("2010-10-01", "2010-12-09")
q3_11, q4_11 = per("2011-07-01", "2011-09-08"), per("2011-10-01", "2011-12-09")
P = pd.DataFrame({"q3_10": q3_10, "q4_10": q4_10, "q3_11": q3_11, "q4_11": q4_11})
P["r10"] = P.q4_10 / P.q3_10; P["r11"] = P.q4_11 / P.q3_11; P["yoy4"] = P.q4_11 / P.q4_10; P["yoy3"] = P.q3_11 / P.q3_10
print(P[["r10", "r11", "yoy3", "yoy4"]].describe().round(2))
print("urun sayisi r11>1.2:", (P.r11 > 1.2).sum(), " r11<0.9:", (P.r11 < 0.9).sum(), " 0.9-1.2:", ((P.r11 >= .9) & (P.r11 <= 1.2)).sum())
print("r10>1.2:", (P.r10 > 1.2).sum())
print("corr(r10,r11) spearman:", P[["r10", "r11"]].corr("spearman").iloc[0, 1])
print("corr(yoy3,yoy4) spearman:", P[["yoy3", "yoy4"]].corr("spearman").iloc[0, 1])
print("hacim agirlikli: toplam q4_11/q3_11", P.q4_11.sum()/P.q3_11.sum(), "yoy4", P.q4_11.sum()/P.q4_10.sum(), "yoy3", P.q3_11.sum()/P.q3_10.sum())
# Q4 yukselisinin kaynagi: q4_11 - q3_11 katki
P["delta11"] = P.q4_11 - P.q3_11
print("Q4_11-Q3_11 artis toplam", P.delta11.sum(), " ilk 5 urun katkisi", P.delta11.nlargest(5).sum(), " pozitif katkilar", P.delta11[P.delta11>0].sum(), " negatif", P.delta11[P.delta11<0].sum())
print(P.delta11.nlargest(8))
# Sezonluk urun: 2010'da r10>1.5 ve 2011'de r11>1.5
seas = ((P.r10 > 1.5) & (P.r11 > 1.5)); print("her iki yil r>1.5:", seas.sum(), list(P.index[seas]))
seas2 = ((P.r10 > 1.25) & (P.r11 > 1.25)); print("her iki yil r>1.25:", seas2.sum())
# 2010 ve 2011 aylik profil korelasyonu urun bazinda
m = d.assign(m=d.date.dt.month, y=d.date.dt.year).groupby(["item_id", "y", "m"])["qty"].sum().unstack("y")
cors = m.groupby(level=0).apply(lambda g: g[2010].corr(g[2011]))
print("urun bazli aylik profil (2010 vs 2011 Oca-Kas) korelasyon medyan:", cors.median().round(2), "  >0.5 olan:", (cors > .5).sum())
# yasam dongusu
fs = d[d.qty > 0].groupby("item_id")["date"].agg(["min", "max"])
cnt = d[d.qty > 0].groupby("item_id").size()
print("ilk satis > 2010-01-15:", (fs["min"] > "2010-01-15").sum(), " son satis < 2011-11-15:", (fs["max"] < "2011-11-15").sum())
print(fs[(fs["min"] > "2010-01-15") | (fs["max"] < "2011-11-15")])
# hacim payi: son 90 gun / ilk
ten = d.assign(h=np.where(d.date < "2010-12-01", "y1", "y2")).groupby(["item_id", "h"])["qty"].sum().unstack()
ten["r"] = ten.y2 / ten.y1
print("yillik (12m) oran dagilimi:", ten.r.describe().round(2))
print("yil2/yil1 <0.5:", (ten.r < .5).sum(), " >1.2:", (ten.r > 1.2).sum())
# urun yogunlugu: top5 urun payi
tt = d.groupby("item_id")["qty"].sum().sort_values(ascending=False)
print("ilk 5 urun payi", tt.iloc[:5].sum()/tt.sum(), "ilk 10", tt.iloc[:10].sum()/tt.sum())
# talep deseni: sifir gun orani (acik gunler)
o = d[d.is_open == 1]
print("acik gunlerde satis olmayan oran (urun-gun):", (o.qty == 0).mean().round(3))
print("Q4 2011: urun bazinda r11 - tablo (ilk 12 hacim)")
print(P.sort_values("q4_11", ascending=False).head(12).round(2))

print("=== d. diger ulkeler ===")
r = raw.rename(columns={"Invoice": "inv", "StockCode": "item_id", "Quantity": "qty", "InvoiceDate": "ts", "Country": "country", "Customer ID": "cid"})
r["item_id"] = r.item_id.astype(str).str.strip()
r = r[(r.qty > 0) & (r.Price > 0) & ~r.inv.astype(str).str.startswith("C") & r.item_id.isin(d.item_id.unique())]
r["date"] = r.ts.dt.normalize()
uk = r[r.country == "United Kingdom"]; ot = r[r.country != "United Kingdom"]
print("ham (iptal eslesmesiz) UK qty", uk.qty.sum(), "diger", ot.qty.sum(), "diger pay", ot.qty.sum() / r.qty.sum())
print("ulke sayisi", ot.country.nunique()); print(ot.groupby("country")["qty"].sum().sort_values(ascending=False).head(8))
wuk = uk.set_index("date")["qty"].resample("W-FRI", label="right", closed="right").sum()
wot = ot.set_index("date")["qty"].resample("W-FRI", label="right", closed="right").sum()
W = pd.DataFrame({"uk": wuk, "ot": wot}).fillna(0).iloc[1:-1]
print("haftalik korelasyon (duzey):", W.corr().iloc[0, 1].round(3))
dl = W.diff().dropna(); print("haftalik fark korelasyonu:", dl.corr().iloc[0, 1].round(3))
for lag in (1, 2, 4):
    print("diger(t) ile uk(t+%d)" % lag, W.ot.corr(W.uk.shift(-lag)).round(3), " (fark)", W.ot.diff().corr(W.uk.diff().shift(-lag)).round(3))
# 4 haftalik
W4 = W.resample("28D").sum()
print("28g blok korelasyonu", W4.corr().iloc[0, 1].round(3))
for lag in (1,):
    print(" 28g: diger(t) uk(t+1):", W4.ot.corr(W4.uk.shift(-1)).round(3))
print("diger ulkelerde Q4/Q3 (70g) 2010:", ot[(ot.date>='2010-10-01')&(ot.date<='2010-12-09')].qty.sum()/ot[(ot.date>='2010-07-01')&(ot.date<='2010-09-08')].qty.sum(),
      " 2011:", ot[(ot.date>='2011-10-01')&(ot.date<='2011-12-09')].qty.sum()/ot[(ot.date>='2011-07-01')&(ot.date<='2011-09-08')].qty.sum())
print("UK ham Q4/Q3 2010:", uk[(uk.date>='2010-10-01')&(uk.date<='2010-12-09')].qty.sum()/uk[(uk.date>='2010-07-01')&(uk.date<='2010-09-08')].qty.sum(),
      " 2011:", uk[(uk.date>='2011-10-01')&(uk.date<='2011-12-09')].qty.sum()/uk[(uk.date>='2011-07-01')&(uk.date<='2011-09-08')].qty.sum())
# diger ulkelerde buyuk tek siparis?
print("diger ulke: en buyuk 5 kalem", ot.qty.nlargest(5).tolist(), " ilk10 kalemin payi", ot.qty.nlargest(10).sum()/ot.qty.sum())
# tum ulkeler tum urunler (50 urun disi) haftalik: oncu gosterge?
W.to_csv(ROOT / "experiments/r3/eda/weekly_uk_other.csv")
