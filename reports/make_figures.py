"""Rapor şekillerini results/ ve experiments/ tablolarından üretir:  python reports/make_figures.py

1. model_comparison_online_retail.png  — test günlük MAE, tüm modeller + önceki final
2. toplam_hata_karsilastirma.png       — test WAPE_28g (ürün başına 28 günlük toplam hatası)
3. iki_olcut_odunlesimi.png            — günlük MAE ile WAPE_28g arasındaki ödünleşim
4. once_sonra_katlar.png               — önceki final vs ensemble, test katı bazında MAE
5. iyilestirme_adimlari.png            — adım adım iyileştirme, doğrulama ve test MAE
6. toplam_talep_yanlilik.png           — haftalık toplam talep: gerçek vs tahminler (yanlılık)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
EXP = ROOT / "experiments"
# Renkler: dataviz referans paleti (açık tema), validate_palette.js ile kontrol edildi
BLUE, ORANGE, GRAY, INK, MUTED, SURF, GRID = "#257de0", "#f47230", "#b9b8b3", "#191919", "#666666", "#ffffff", "#ebebea"
LABELS = {"ensemble": "Günlük final: ensemble (LightGBM×5 + medyan)", "lightgbm": "LightGBM (yeni ayar, tek)",
          "xgboost": "XGBoost", "random_forest": "Random Forest", "mm_28_open": "MM-28 (açık gün medyanı)",
          "ma_28": "MA-28", "ma_7": "MA-7", "persistence": "Persistence", "seasonal_naive_7": "Mevsimsel Naive (7)",
          "old": "Önceki final: LightGBM", "ensemble_total": "Toplam çıktı: ensemble_total (stok için)"}
FINALS = ("ensemble", "ensemble_total")   # yeni finaller (mavi)
OLD_FINAL_MAE = 42.675        # önceki commit'teki results/model_comparison.csv (lightgbm)
OLD_PREDS = EXP / "agent_a" / "preds_REF_baseline_s42.parquet"   # önceki finalin test tahminleri (yeniden üretim)


def style(ax, xgrid=True):
    ax.set_facecolor(SURF)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRAY)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x" if xgrid else "y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_comparison():
    s = pd.read_csv(ROOT / "results" / "model_comparison.csv")
    s = pd.concat([s, pd.DataFrame([{"model": "old", "MAE": OLD_FINAL_MAE}])]).sort_values("MAE", ascending=False)
    ma28 = float(s.loc[s["model"] == "ma_28", "MAE"].iloc[0])
    fig, ax = plt.subplots(figsize=(9.4, 5.0), facecolor=SURF)
    style(ax)
    colors = [BLUE if m in FINALS else ORANGE if m == "old" else GRAY for m in s["model"]]
    bars = ax.barh([LABELS[m] for m in s["model"]], s["MAE"], color=colors, height=0.62)
    for b, m in zip(bars, s["model"]):
        if m == "ensemble_total":
            b.set_hatch("///")
            b.set_edgecolor(SURF)
    for y, v in enumerate(s["MAE"]):
        ax.text(v + 0.5, y, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(ma28 * 0.9, color=INK, lw=1, ls="--")
    ax.text(ma28 * 0.9 + 0.4, len(s) - 1, "başarı eşiği\n(MA-28 − %10)", fontsize=8, color=MUTED, va="center")
    ax.set_xlim(0, s["MAE"].max() * 1.1)
    ax.set_xlabel("Günlük MAE (adet/gün) — düşük daha iyi", color=MUTED, fontsize=9)
    ax.set_title("Test günlük MAE · Online Retail II · 3 test katı × 28 gün\n"
                 "mavi = yeni finaller (çizgili = toplam çıktı), turuncu = önceki final, gri = diğer",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison_online_retail.png", dpi=150)


def fig_total_error():
    s = pd.read_csv(ROOT / "results" / "model_comparison.csv").sort_values("WAPE_28g", ascending=False)
    fig, ax = plt.subplots(figsize=(9.4, 4.8), facecolor=SURF)
    style(ax)
    colors = [BLUE if m == "ensemble_total" else GRAY for m in s["model"]]
    ax.barh([LABELS[m] for m in s["model"]], s["WAPE_28g"], color=colors, height=0.62)
    for y, v in enumerate(s["WAPE_28g"]):
        ax.text(v + 0.8, y, f"%{v:.1f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, s["WAPE_28g"].max() * 1.12)
    ax.set_xlabel("WAPE_28g (%) — düşük daha iyi", color=MUTED, fontsize=9)
    ax.set_title("Stok kararı için ürün başına 28 günlük toplam hatası (test)\n"
                 "mavi = toplam çıktı (ensemble_total), gri = diğer modeller",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "toplam_hata_karsilastirma.png", dpi=150)


def fig_tradeoff():
    s = pd.read_csv(ROOT / "results" / "model_comparison.csv")
    fig, ax = plt.subplots(figsize=(9.4, 5.4), facecolor=SURF)
    style(ax, xgrid=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    # (dx, dy, ha) nokta başına etiket kaydırması — çakışmayı önlemek için elle
    off = {"ensemble": (-8, 9, "right"), "ensemble_total": (9, 8, "left"), "lightgbm": (10, -12, "left"),
           "mm_28_open": (10, 6, "left"), "xgboost": (9, 7, "left"), "random_forest": (9, 2, "left"),
           "ma_28": (9, 2, "left"), "ma_7": (-8, 8, "right"), "persistence": (-8, 8, "right"),
           "seasonal_naive_7": (9, -14, "left")}
    for _, r in s.iterrows():
        m = r["model"]
        c = BLUE if m in FINALS else GRAY
        ax.scatter(r["MAE"], r["WAPE_28g"], s=110 if m in FINALS else 70, color=c, edgecolor=SURF, linewidth=1.5, zorder=3)
        dx, dy, ha = off[m]
        ax.annotate(LABELS[m].split(" (")[0].split(": ")[-1], (r["MAE"], r["WAPE_28g"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=9, color=INK if m in FINALS else MUTED,
                    fontweight="bold" if m in FINALS else "normal")
    ax.annotate("daha iyi", xy=(0.02, 0.03), xycoords="axes fraction", fontsize=9, color=MUTED, ha="left")
    ax.set_xlabel("Günlük MAE (adet/gün) — düşük daha iyi", color=MUTED, fontsize=9)
    ax.set_ylabel("WAPE_28g (%) — düşük daha iyi", color=MUTED, fontsize=9)
    ax.set_xlim(s["MAE"].min() - 2, s["MAE"].max() + 5)
    ax.set_ylim(s["WAPE_28g"].min() - 6, s["WAPE_28g"].max() + 7)
    ax.set_title("İki ölçüt arasındaki ödünleşim (test): sol alt köşe her iki ölçüte göre daha iyi\n"
                 "Günlük şekil için ensemble, 28 günlük toplam için ensemble_total",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "iki_olcut_odunlesimi.png", dpi=150)


def fold_mae(p: pd.DataFrame, y="y", pred="pred") -> pd.Series:
    return (p[y] - p[pred]).abs().groupby(p["fold"]).mean()


def fig_folds():
    new = pd.read_parquet(ROOT / "results" / "predictions.parquet")
    new = new[new["model"] == "ensemble"]
    old = pd.read_parquet(OLD_PREDS)
    a, b = fold_mae(old, "qty"), fold_mae(new)
    names = ["Kat 1\n17 Eyl – 14 Eki", "Kat 2\n15 Eki – 11 Kas", "Kat 3\n12 Kas – 9 Ara"]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURF)
    style(ax, xgrid=False)
    x = range(3)
    w = 0.36
    ax.bar([i - w / 2 - 0.01 for i in x], a.values, w, color=ORANGE, label="Önceki final (LightGBM)")
    ax.bar([i + w / 2 + 0.01 for i in x], b.values, w, color=BLUE, label="Ensemble (LightGBM×5 + medyan)")
    for i in x:
        ax.text(i - w / 2 - 0.01, a.values[i] + 0.5, f"{a.values[i]:.1f}", ha="center", fontsize=9, color=INK)
        ax.text(i + w / 2 + 0.01, b.values[i] + 0.5, f"{b.values[i]:.1f}", ha="center", fontsize=9, color=INK)
        d = (b.values[i] / a.values[i] - 1) * 100
        ax.text(i, max(a.values[i], b.values[i]) + 3.2, f"{d:+.1f}%", ha="center", fontsize=9, color=MUTED)
    ax.set_xticks(list(x), names)
    ax.set_ylim(0, max(a.max(), b.max()) * 1.32)
    ax.set_ylabel("MAE (adet/gün)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("Test katı bazında MAE — ilk iki katta iyileşme, 3. katta (Noel) iyileşme yok",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "once_sonra_katlar.png", dpi=150)


def fig_steps():
    val = pd.read_csv(EXP / "integrate" / "select_results.csv").set_index("aday")
    test = pd.read_csv(EXP / "integrate" / "test_results.csv").set_index("yontem")
    old = pd.read_parquet(OLD_PREDS)
    steps = [
        ("Önceki\nfinal", 37.123, fold_mae(old, "qty").mean()),
        ("+ 5 tohum", val.loc["R", "tek_basina_MAE"], test.loc["R bag5 tek", "MAE"]),
        ("+ Tweedie 1.9\n+ zaman ağ.", val.loc["B", "tek_basina_MAE"], test.loc["B tek", "MAE"]),
        ("+ EWM /\ngeçen yıl", val.loc["AB", "tek_basina_MAE"], test.loc["AB tek", "MAE"]),
        ("+ medyan\n(ensemble)", val.loc["AB", "harman_MAE"], test.loc["SEÇİLEN: AB + med28 (w=0.4)", "MAE"]),
    ]
    df = pd.DataFrame(steps, columns=["adim", "val", "test"])
    df.to_csv(ROOT / "results" / "iyilestirme_adimlari.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURF, sharey=False)
    for ax, col, title, color in [(axes[0], "val", "Doğrulama katları (Haz–Eyl 2011) — seçim burada yapıldı", BLUE),
                                  (axes[1], "test", "Test katları (Eyl–Ara 2011) — yalnızca sonda ölçüldü", ORANGE)]:
        style(ax, xgrid=False)
        ax.plot(range(len(df)), df[col], color=color, lw=2, marker="o", ms=8,
                markeredgecolor=SURF, markeredgewidth=2)
        for i, v in enumerate(df[col]):
            ax.text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(df)), df["adim"], fontsize=8)
        lo, hi = df[col].min(), df[col].max()
        ax.set_ylim(lo - 0.4, hi + 0.4)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_ylabel("MAE (adet/gün)", color=MUTED, fontsize=9)
    fig.suptitle("Adım adım iyileştirme (her adım bir öncekinin üstüne eklenir)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "iyilestirme_adimlari.png", dpi=150)


def fig_bias():
    allp = pd.read_parquet(ROOT / "results" / "predictions.parquet")
    p = allp[allp["model"].isin(["ensemble", "ensemble_total"])]
    wide = p.pivot_table(index="date", columns="model", values="pred", aggfunc="sum")
    y = allp[allp["model"] == "ensemble"].groupby("date")["y"].sum()
    old = pd.read_parquet(OLD_PREDS).groupby("date")["pred"].sum()
    day = pd.DataFrame({"y": y, "ens": wide["ensemble"], "tot": wide["ensemble_total"], "old": old})
    g = day.resample("W-SUN")
    wk = g.sum()[g.size() == 7]                      # yalnızca tam haftalar
    fig, ax = plt.subplots(figsize=(9.6, 4.6), facecolor=SURF)
    style(ax, xgrid=False)
    ax.plot(wk.index, wk["y"], color=INK, lw=2, marker="o", ms=6)
    ax.plot(wk.index, wk["old"], color=ORANGE, lw=2, marker="o", ms=6)
    ax.plot(wk.index, wk["ens"], color=BLUE, lw=2, marker="o", ms=6)
    ax.plot(wk.index, wk["tot"], color=BLUE, lw=2, ls=(0, (4, 2)), marker="s", ms=6)
    last = wk.index[-1]
    r = {c: day[c].sum() / day["y"].sum() for c in ["old", "ens", "tot"]}   # 84 test gününün tamamı
    ends = [("y", "Gerçek satış", INK, 0), ("tot", f"ensemble_total (toplamın %{r['tot']*100:.0f}'i)", BLUE, 0),
            ("ens", f"Ensemble (toplamın %{r['ens']*100:.0f}'i)", BLUE, -12),
            ("old", f"Önceki final (toplamın %{r['old']*100:.0f}'i)", ORANGE, 12)]
    for col, lab, c, dy in ends:
        ax.annotate(lab, (last, wk[col].iloc[-1]), xytext=(8, dy), textcoords="offset points",
                    fontsize=8.5, color=INK, va="center")
    ax.set_xlim(wk.index[0] - pd.Timedelta(days=3), last + pd.Timedelta(days=42))
    ax.set_xticks(wk.index[::2])
    ax.xaxis.set_major_formatter(__import__("matplotlib.dates").dates.DateFormatter("%d.%m.%Y"))
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace(",", "."))
    ax.set_ylabel("Haftalık toplam adet (50 ürün)", color=MUTED, fontsize=9)
    ax.set_title("Toplam talep: MAE-odaklı modeller talebi düşük tahmin ediyor; ensemble_total açığı azaltıyor\n"
                 "(yüzdeler 84 test gününün toplam tahmini / toplam gerçek; yalnızca tam haftalar)",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "toplam_talep_yanlilik.png", dpi=150)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_comparison()
    fig_total_error()
    fig_tradeoff()
    fig_folds()
    fig_steps()
    fig_bias()
    print("Kaydedildi:", *sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
