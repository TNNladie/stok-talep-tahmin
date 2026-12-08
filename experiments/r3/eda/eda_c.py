# ruff: noqa: E702, E501
"""EDA e: mevcut tahminlerin hata analizi (results/predictions.parquet, test katları)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
p = pd.read_parquet(ROOT / "results/predictions.parquet")
cut = {0: "2011-09-16", 1: "2011-10-14", 2: "2011-11-11"}
for m in ("ensemble", "ensemble_total", "mm_28_open", "lightgbm", "ma_28"):
    g = p[p.model == m]
    print(m, "MAE", round((g.y - g.pred).abs().mean(), 2), "Bias", round(g.pred.sum()/g.y.sum(), 3),
          " kat bias", [round(x.pred.sum()/x.y.sum(), 3) for _, x in g.groupby("fold")])
E = p[p.model.isin(["ensemble", "ensemble_total"])].copy()
E["blk"] = ((E.date - E.fold.map(lambda f: pd.Timestamp(cut[f]))).dt.days - 1) // 7
W = E.groupby(["model", "fold", "blk"]).agg(y=("y", "sum"), p=("pred", "sum")).reset_index()
W["bias"] = W.p / W.y
print(W.pivot_table(index=["fold", "blk"], columns="model", values=["y", "p"]).round(0))
print(W.groupby("model").apply(lambda g: pd.Series({"WEEK_STORE_WAPE": (g.y - g.p).abs().sum()/g.y.sum()*100, "bias": g.p.sum()/g.y.sum()})))
print(W.groupby(["model", "fold"]).apply(lambda g: pd.Series({"WEEK_STORE_WAPE": (g.y - g.p).abs().sum()/g.y.sum()*100, "bias": g.p.sum()/g.y.sum()})))
# urun duzeyi
for m in ("ensemble", "ensemble_total"):
    g = E[E.model == m].groupby("item_id").agg(y=("y", "sum"), p=("pred", "sum"))
    g["gap"] = g.y - g.p; g["bias"] = g.p / g.y
    tot_gap = g.gap.sum()
    print(m, "toplam acik", tot_gap, " ilk5 urun acigi", g.gap.nlargest(5).sum(), " ilk10", g.gap.nlargest(10).sum(), " pozitif acik urun", (g.gap > 0).sum())
    print(g.sort_values("gap", ascending=False).head(8).round(2))
    print(" urun bias medyan", g.bias.median().round(2), " bias<0.8:", (g.bias < .8).sum(), " >1.2:", (g.bias > 1.2).sum())
# kalem buyuklugu: tahmin edilemeyen buyuk siparisler. Test donemi buyuk-kalem hacmi
L = pd.read_parquet(ROOT / "experiments/r2_a2/lines.parquet")
T = L[L.date > "2011-09-16"]
print("test donemi hacim", T.qty.sum(), " >=200 kalem payi", T[T.qty >= 200].qty.sum() / T.qty.sum(), " >=500", T[T.qty >= 500].qty.sum()/T.qty.sum(), ">=1000", T[T.qty>=1000].qty.sum()/T.qty.sum())
# gunluk: y vs tahmin ensemble, acik gun sayisi
g = E[E.model == "ensemble"]
print("test: gunluk toplam y ortalama (acik gun)", g[g.pred > 0].groupby("date").y.sum().mean(), g[g.pred > 0].groupby("date").pred.sum().mean())
# Test donemi: seviye (28g onceki ma) vs gercek? Kesim oncesi son 28g ortalama gunluk toplam vs ufuk gunluk toplam
d = pd.read_parquet(ROOT / "data/processed/daily.parquet")
tot = d.groupby("date").qty.sum(); op = d.drop_duplicates("date").set_index("date").is_open
for f, c in cut.items():
    c = pd.Timestamp(c); h = tot[c - pd.Timedelta(days=27):c]; oh = op[h.index]
    nx = tot[c + pd.Timedelta(days=1):c + pd.Timedelta(days=28)]; on = op[nx.index]
    prev = tot[c - pd.Timedelta(days=364+27):c - pd.Timedelta(days=364)]
    nyr = tot[c - pd.Timedelta(days=364) + pd.Timedelta(days=1):c - pd.Timedelta(days=364) + pd.Timedelta(days=28)]
    print(f, c.date(), "son28g acik-gun ort", round(h.sum()/oh.sum()), "ufuk acik-gun ort", round(nx.sum()/on.sum()), "oran", round((nx.sum()/on.sum())/(h.sum()/oh.sum()), 3),
          "| gecen yil ayni donem: onceki28", round(prev.sum()), "ufuk", round(nyr.sum()), "oran", round(nyr.sum()/prev.sum(), 3), " acik gun ufuk", on.sum())
