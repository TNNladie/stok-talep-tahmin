# ruff: noqa: E702, E501
"""EDA grafikleri (Türkçe etiketli, sade) -> experiments/r3/eda/*.png"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 110, "font.size": 9})
C1, C2, C3, GR = "#1f77b4", "#d95f02", "#2a9d5c", "#888888"
d = pd.read_parquet(ROOT / "data/processed/daily.parquet")
L = pd.read_parquet(ROOT / "experiments/r2_a2/lines.parquet")
raw = pd.read_parquet(ROOT / "data/raw/online_retail_ii.parquet")
tot = d.groupby("date").qty.sum()
wk = tot.resample("W-FRI", label="right", closed="right").sum().iloc[1:-1]

# 1) haftalik seri + yil karsilastirma
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
ax[0].plot(wk.index, wk.values, color=C1, lw=1.3)
for t, lab in (("2010-09-17", "Test öncesi 2010 Q4"), ("2011-09-16", "Test başlangıcı")):
    ax[0].axvline(pd.Timestamp(t), color=GR, ls="--", lw=.8)
ax[0].set_title("Mağaza toplamı (50 ürün), haftalık adet"); ax[0].set_ylabel("adet / hafta")
ax[0].text(pd.Timestamp("2011-09-20"), wk.max() * .93, "test\nkatları", fontsize=8, color=GR)
ax[0].text(pd.Timestamp("2010-09-20"), wk.max() * .93, "dev Q4\nkesimleri", fontsize=8, color=GR)
t = tot.to_frame("q"); iso = t.index.isocalendar(); t["y"] = iso.year.values; t["w"] = iso.week.values
pv = t.groupby(["y", "w"]).q.sum().unstack(0).loc[2:52]
for y, c in ((2010, C1), (2011, C2)):
    ax[1].plot(pv.index, pv[y], color=c, label=str(y), lw=1.3)
ax[1].set_title("Aynı ISO haftası: 2010 ve 2011"); ax[1].set_xlabel("ISO hafta no"); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "01_haftalik_seri.png"); plt.close(fig)

# 2) kalem buyuklugu + musteri yogunlugu
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
q = L.qty.sort_values(ascending=False).to_numpy(); cs = np.cumsum(q) / q.sum(); x = np.arange(1, len(q) + 1) / len(q) * 100
ax[0].plot(x, cs * 100, color=C1); ax[0].set_xlim(0, 25)
for pct in (1, 5):
    i = int(len(q) * pct / 100) - 1; ax[0].plot(x[i], cs[i] * 100, "o", color=C2); ax[0].annotate(f"ilk %{pct} → %{cs[i]*100:.0f}", (x[i], cs[i] * 100), xytext=(6, -12), textcoords="offset points")
ax[0].set_title("Büyük kalemler: hacmin birikimli payı"); ax[0].set_xlabel("kalemler (büyükten küçüğe, %)"); ax[0].set_ylabel("hacim payı (%)")
c = L.dropna(subset=["customer_id"]).groupby("customer_id").qty.sum().sort_values(ascending=False)
ks = np.arange(1, 101); ax[1].plot(ks, np.cumsum(c.values[:100]) / L.qty.sum() * 100, color=C1)
for k in (10, 50):
    v = c.iloc[:k].sum() / L.qty.sum() * 100; ax[1].plot(k, v, "o", color=C2); ax[1].annotate(f"ilk {k} → %{v:.0f}", (k, v), xytext=(6, -12), textcoords="offset points")
ax[1].set_title("Müşteri yoğunluğu (toplam hacim)"); ax[1].set_xlabel("müşteri sırası"); ax[1].set_ylabel("hacim payı (%)")
ci = L.dropna(subset=["customer_id"]).groupby(["customer_id", "invoice"]).agg(date=("date", "first")).reset_index()
gaps = []
for cid in c.index[:20]:
    dd = ci[ci.customer_id == cid].sort_values("date").date.diff().dt.days.dropna()
    if len(dd) > 2:
        gaps.append(dd.std() / dd.mean())
ax[2].hist(gaps, bins=np.arange(0, 1.8, .15), color=C3, edgecolor="white"); ax[2].axvline(1, color=GR, ls="--"); ax[2].axvline(.5, color=GR, ls=":")
ax[2].set_title("İlk 20 müşteri: sipariş aralığı değişim katsayısı"); ax[2].set_xlabel("CV (1 = Poisson/rastgele, <0.5 = düzenli)"); ax[2].set_ylabel("müşteri sayısı")
fig.tight_layout(); fig.savefig(OUT / "02_bilesenler.png"); plt.close(fig)

# 3) urun duzeyi
def per(a, b): return d[(d.date >= a) & (d.date <= b)].groupby("item_id").qty.sum()
q3_10, q4_10, q3_11, q4_11 = per("2010-07-01", "2010-09-08"), per("2010-10-01", "2010-12-09"), per("2011-07-01", "2011-09-08"), per("2011-10-01", "2011-12-09")
r10, r11 = (q4_10 / q3_10).clip(0.1, 30), (q4_11 / q3_11).clip(0.1, 30)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(r10, r11, s=np.sqrt(q4_11) * .6, color=C1, alpha=.6); ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].plot([.1, 30], [.1, 30], color=GR, ls="--", lw=.8); ax[0].axhline(1, color=GR, lw=.5); ax[0].axvline(1, color=GR, lw=.5)
ax[0].set_xlabel("Q4/Q3 oranı 2010"); ax[0].set_ylabel("Q4/Q3 oranı 2011"); ax[0].set_title("Ürün bazlı Q4/Q3 (balon = Q4 2011 hacmi)\nSpearman 0.49")
dl = (q4_11 - q3_11).sort_values(ascending=False)
top = pd.concat([dl.head(8), dl.tail(4)]); ax[1].barh(top.index[::-1], top.values[::-1], color=[C3 if v > 0 else C2 for v in top.values[::-1]])
ax[1].set_title("2011: Q4 − Q3 farkı (adet, 70 gün), ilk 8 artış / son 4 düşüş"); ax[1].set_xlabel("adet"); ax[1].set_ylabel("ürün (StockCode)")
fig.tight_layout(); fig.savefig(OUT / "03_urun_sezon.png"); plt.close(fig)

# 4) diger ulkeler
W = pd.read_csv(OUT / "weekly_uk_other.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
ax[0].plot(W.index, W.uk, color=C1, label="İngiltere (sol)"); ax[0].set_ylabel("İngiltere adet/hafta")
a2 = ax[0].twinx(); a2.plot(W.index, W.ot, color=C2, label="Diğer ülkeler (sağ)", lw=1); a2.set_ylabel("Diğer ülkeler adet/hafta"); a2.grid(False); a2.spines["right"].set_visible(True)
ax[0].set_title("Aynı 50 ürün: İngiltere ve diğer ülkeler (haftalık, ham satış)")
l1, n1 = ax[0].get_legend_handles_labels(); l2, n2 = a2.get_legend_handles_labels(); ax[0].legend(l1 + l2, n1 + n2, frameon=False, loc="upper left")
ax[1].scatter(W.ot, W.uk, s=12, color=C1, alpha=.6); ax[1].set_xlabel("Diğer ülkeler (hafta)"); ax[1].set_ylabel("İngiltere (hafta)")
ax[1].set_title(f"Eşzamanlı korelasyon r = {W.corr().iloc[0,1]:.2f}")
fig.tight_layout(); fig.savefig(OUT / "04_diger_ulkeler.png"); plt.close(fig)

# 5) tahmin vs gercek (test katlari)
p = pd.read_parquet(ROOT / "results/predictions.parquet")
cut = {0: "2011-09-16", 1: "2011-10-14", 2: "2011-11-11"}
E = p[p.model.isin(["ensemble", "ensemble_total"])].copy()
E["blk"] = ((E.date - E.fold.map(lambda f: pd.Timestamp(cut[f]))).dt.days - 1) // 7
E["wk"] = E.fold * 4 + E.blk
Wk = E.groupby(["model", "wk"]).agg(y=("y", "sum"), p=("pred", "sum")).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
yy = Wk[Wk.model == "ensemble"]; ax[0].plot(yy.wk, yy.y, "o-", color="black", label="gerçek")
for m, c, lab in (("ensemble", C2, "ensemble (günlük)"), ("ensemble_total", C1, "ensemble_total (stok)")):
    z = Wk[Wk.model == m]; ax[0].plot(z.wk, z.p, "s--", color=c, label=lab)
ax[0].set_xticks(range(12)); ax[0].set_xticklabels([f"K{w//4+1}\nH{w%4+1}" for w in range(12)], fontsize=7)
ax[0].set_ylabel("adet / hafta"); ax[0].set_title("Test katlarında haftalık mağaza toplamı (K=kat, H=hafta)"); ax[0].legend(frameon=False)
g = E[E.model == "ensemble"].groupby("item_id").agg(y=("y", "sum"), p=("pred", "sum")); g["gap"] = g.y - g.p
top = g.gap.nlargest(10); ax[1].barh(top.index[::-1], top.values[::-1], color=C2)
ax[1].set_title(f"ensemble: ürün başına toplam açık (ilk 10 = %{top.sum()/g.gap.sum()*100:.0f})"); ax[1].set_xlabel("gerçek − tahmin (adet, 84 gün)")
fig.tight_layout(); fig.savefig(OUT / "05_tahmin_hatasi.png"); plt.close(fig)
print("ok")
