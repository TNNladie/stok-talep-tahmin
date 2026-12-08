# ruff: noqa: E702, E501
"""EDA e (devam): ölçek duyarlılığı, haftalık tahmin edilebilirlik tabanı."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
p = pd.read_parquet(ROOT / "results/predictions.parquet")
g = p[p.model == "ensemble"]
for k in (1, 1.25, 1.5, 1.75, 2.0, 2.5):
    q = g.pred * k
    print("ensemble x", k, "MAE", round((g.y - q).abs().mean(), 2), "Bias", round(q.sum() / g.y.sum(), 3))
g2 = p[p.model == "ensemble_total"]
for k in (1, 1.2, 1.4):
    q = g2.pred * k
    print("ens_total x", k, "MAE", round((g2.y - q).abs().mean(), 2), "Bias", round(q.sum() / g2.y.sum(), 3))
# gunluk ort / medyan (acik gun-urun)
d = pd.read_parquet(ROOT / "data/processed/daily.parquet")
o = d[(d.is_open == 1) & (d.date >= "2011-09-17")]
print("test acik urun-gun: ort", o.qty.mean().round(2), "medyan", o.qty.median(), " sifir oranı", (o.qty == 0).mean().round(3))
print("test: tek gunluk MAE sabit medyan", (o.qty - o.qty.median()).abs().mean().round(1))
# haftalik mağaza toplami: orakl taban (merkezi 4 komsu hafta ortalamasi)
tot = d.groupby("date").qty.sum()
wk = tot.resample("W-FRI", label="right", closed="right").sum().iloc[1:-1]
nb = (wk.shift(1) + wk.shift(-1) + wk.shift(2) + wk.shift(-2)) / 4
w = pd.DataFrame({"y": wk, "nb": nb}).dropna()
w2 = w["2010-09":"2011-12"]
print("haftalik toplam, komsu hafta ort. WAPE (oracle yumusatma):", ((w.y - w.nb).abs().sum() / w.y.sum() * 100).round(1),
      " test donemi:", ((w2.y - w2.nb).abs()[w2.index >= "2011-09-23"].sum() / w2.y[w2.index >= "2011-09-23"].sum() * 100).round(1))
# haftalik toplamin Poisson-bilesik gurultusu: haftalik toplamin varyans katkisi buyuk siparisten
Lw = pd.read_parquet(ROOT / "experiments/r2_a2/lines.parquet")
Lw["wk"] = Lw.date.dt.to_period("W-FRI")
big = Lw[Lw.qty >= 200].groupby("wk").qty.sum(); allw = Lw.groupby("wk").qty.sum()
bw = pd.DataFrame({"big": big, "all": allw}).fillna(0)
print("haftalik toplamin buyuk kalem (>=200) payi: ort", (bw.big.sum()/bw["all"].sum()).round(3), " std(big)/std(all)", (bw.big.std()/bw["all"].std()).round(2),
      "corr(big,all)", bw.corr().iloc[0,1].round(2))
small = (bw["all"] - bw.big)
print("kucuk kalemler (<200) haftalik: CV", (small.std()/small.mean()).round(2), " buyuk kalemler CV", (bw.big.std()/bw.big.mean()).round(2))
# kucuk kalem Q4 2011 vs Q3 2011 (70g)
Ls = Lw[Lw.qty < 200]; Lb = Lw[Lw.qty >= 200]
for nm, X in (("kucuk(<200)", Ls), ("buyuk(>=200)", Lb)):
    for y in (2010, 2011):
        a = X[(X.date >= f"{y}-07-01") & (X.date <= f"{y}-09-08")].qty.sum(); b = X[(X.date >= f"{y}-10-01") & (X.date <= f"{y}-12-09")].qty.sum()
        print(nm, y, "Q3(70g)", a, "Q4(70g)", b, "oran", round(b/a, 2))
