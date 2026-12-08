"""Rapor şekillerini results/ ve experiments/ tablolarından üretir:  python reports/make_figures.py

1. model_comparison_online_retail.png  — test günlük MAE, tüm modeller + önceki final
2. toplam_hata_karsilastirma.png       — test WAPE_28g (ürün başına 28 günlük toplam hatası)
3. iki_olcut_odunlesimi.png            — günlük MAE ile WAPE_28g arasındaki ödünleşim
4. once_sonra_katlar.png               — önceki final vs ensemble, test katı bazında MAE
5. iyilestirme_adimlari.png            — adım adım iyileştirme, doğrulama ve test MAE
6. toplam_talep_yanlilik.png           — haftalık toplam talep: gerçek vs stock / ensemble_total / ensemble (yanlılık)
7. hedef_karsilastirma.png             — Tur 3 hedef ölçütleri (Bias, WEEK_STORE_WAPE, WAPE_28g) × modeller, hedef çizgileriyle

Renk anlamı (tüm şekillerde aynı): mavi = stock (stok çıktısı, Tur 3), turuncu = ensemble_total (önceki stok çıktısı),
koyu çerçeveli gri = ensemble (günlük çıktı), gri = diğer modeller, çizgili açık gri = önceki commit'teki final.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
EXP = ROOT / "experiments"
# Renkler: dataviz referans paleti (açık tema), validate_palette.js ile kontrol edildi
BLUE, ORANGE, GRAY, INK, MUTED, SURF, GRID = "#257de0", "#f47230", "#b9b8b3", "#191919", "#666666", "#ffffff", "#ebebea"
LABELS = {"stock": "Stok çıktısı: stock (baz + toptan)", "ensemble": "Günlük çıktı: ensemble (LightGBM×5 + medyan)",
          "ensemble_total": "Önceki stok çıktısı: ensemble_total", "lightgbm": "LightGBM (yeni ayar, tek)",
          "xgboost": "XGBoost", "random_forest": "Random Forest", "mm_28_open": "MM-28 (açık gün medyanı)",
          "ma_28_open": "MA-28 açık gün (kapalı gün 0)", "ma_28": "MA-28 (kapalı gün sıfırlanmaz)", "ma_7": "MA-7",
          "persistence": "Persistence", "seasonal_naive_7": "Mevsimsel Naive (7)", "old": "Önceki final: LightGBM"}
SHORT = {"stock": "stock", "ensemble": "ensemble", "ensemble_total": "ensemble_total", "lightgbm": "LightGBM",
         "xgboost": "XGBoost", "random_forest": "Random Forest", "mm_28_open": "MM-28", "ma_28_open": "MA-28 açık gün",
         "ma_28": "MA-28", "ma_7": "MA-7", "persistence": "Persistence", "seasonal_naive_7": "Mevsimsel Naive"}
FINALS = ("stock", "ensemble_total", "ensemble")
# hedef ölçütleri (Tur 3; WEEK ve WAPE_28g revize hedefleri raporda gerekçelendirilmiştir)
GOAL = {"Bias": (0.90, 1.10), "WEEK_STORE_WAPE": (None, 22.0), "WAPE_28g": (None, 30.0)}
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


def bar_style(m: str) -> dict:
    """Model -> çubuk görünümü (renk anlamı dosya başındaki açıklamada)."""
    if m == "stock":
        return dict(color=BLUE)
    if m == "ensemble_total":
        return dict(color=ORANGE)
    if m == "ensemble":
        return dict(color=GRAY, edgecolor=INK, linewidth=1.2)
    if m == "old":
        return dict(color="#e3e2de", edgecolor=GRAY, hatch="///")
    return dict(color=GRAY)


def fig_comparison():
    s = pd.read_csv(ROOT / "results" / "model_comparison.csv")
    s = pd.concat([s, pd.DataFrame([{"model": "old", "MAE": OLD_FINAL_MAE}])]).sort_values("MAE", ascending=False)
    ma28 = float(s.loc[s["model"] == "ma_28", "MAE"].iloc[0])
    fig, ax = plt.subplots(figsize=(9.8, 5.8), facecolor=SURF)
    style(ax)
    bars = ax.barh([LABELS[m] for m in s["model"]], s["MAE"], height=0.62)
    for b, m in zip(bars, s["model"]):
        for k, v in bar_style(m).items():
            getattr(b, f"set_{k}")(v)
    for y, v in enumerate(s["MAE"]):
        ax.text(v + 0.5, y, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(ma28 * 0.9, color=INK, lw=1, ls="--")
    ax.text(ma28 * 0.9 + 0.4, len(s) - 1, "başarı eşiği\n(MA-28 − %10)", fontsize=8, color=MUTED, va="center")
    ax.set_xlim(0, s["MAE"].max() * 1.1)
    ax.set_xlabel("Günlük MAE (adet/gün) — düşük daha iyi", color=MUTED, fontsize=9)
    ax.set_title("Test günlük MAE · Online Retail II · 3 test katı × 28 gün\n"
                 "mavi = stock (stok çıktısı), turuncu = önceki stok çıktısı, koyu çerçeve = günlük çıktı, gri = diğer",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison_online_retail.png", dpi=150)


def fig_total_error():
    s = pd.read_csv(ROOT / "results" / "model_comparison.csv").sort_values("WAPE_28g", ascending=False)
    fig, ax = plt.subplots(figsize=(9.8, 5.2), facecolor=SURF)
    style(ax)
    bars = ax.barh([LABELS[m] for m in s["model"]], s["WAPE_28g"], height=0.62)
    for b, m in zip(bars, s["model"]):
        for k, v in bar_style(m).items():
            getattr(b, f"set_{k}")(v)
    for y, v in enumerate(s["WAPE_28g"]):
        ax.text(v + 0.8, y, f"%{v:.1f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, s["WAPE_28g"].max() * 1.12)
    ax.set_xlabel("WAPE_28g (%) — düşük daha iyi", color=MUTED, fontsize=9)
    ax.set_title("Stok kararı için ürün başına 28 günlük toplam hatası (test)\n"
                 "mavi = stock, turuncu = ensemble_total, koyu çerçeve = ensemble, gri = diğer modeller",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "toplam_hata_karsilastirma.png", dpi=150)


def fig_tradeoff():
    s = pd.read_csv(ROOT / "results" / "model_comparison.csv")
    fig, ax = plt.subplots(figsize=(9.8, 5.8), facecolor=SURF)
    style(ax, xgrid=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    # (dx, dy, ha) nokta başına etiket kaydırması — çakışmayı önlemek için elle
    off = {"ensemble": (-8, 9, "right"), "ensemble_total": (9, 8, "left"), "lightgbm": (10, -12, "left"),
           "mm_28_open": (10, 6, "left"), "xgboost": (9, 7, "left"), "random_forest": (-9, -13, "right"),
           "ma_28": (9, 2, "left"), "ma_7": (-8, 8, "right"), "persistence": (-8, 8, "right"),
           "seasonal_naive_7": (9, -14, "left"), "stock": (11, -3, "left"), "ma_28_open": (-9, 9, "right")}
    for _, r in s.iterrows():
        m = r["model"]
        st = bar_style(m)
        fin = m in FINALS
        ax.scatter(r["MAE"], r["WAPE_28g"], s=120 if fin else 70, color=st["color"], edgecolor=st.get("edgecolor", SURF),
                   linewidth=1.5, zorder=3)
        dx, dy, ha = off[m]
        ax.annotate(SHORT[m], (r["MAE"], r["WAPE_28g"]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=9, color=INK if fin else MUTED, fontweight="bold" if fin else "normal")
    ax.annotate("daha iyi", xy=(0.02, 0.03), xycoords="axes fraction", fontsize=9, color=MUTED, ha="left")
    ax.set_xlabel("Günlük MAE (adet/gün) — düşük daha iyi", color=MUTED, fontsize=9)
    ax.set_ylabel("WAPE_28g (%) — düşük daha iyi", color=MUTED, fontsize=9)
    ax.set_xlim(s["MAE"].min() - 2, s["MAE"].max() + 5)
    ax.set_ylim(s["WAPE_28g"].min() - 6, s["WAPE_28g"].max() + 7)
    ax.set_title("İki ölçüt arasındaki ödünleşim (test): sol alt köşe her iki ölçüte göre daha iyi\n"
                 "Günlük şekil için ensemble; toplam için stock ve ensemble_total (Bias için bkz. hedef_karsilastirma.png)",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "iki_olcut_odunlesimi.png", dpi=150)


def fold_mae(p: pd.DataFrame, y="y", pred="pred") -> pd.Series:
    return (p[y] - p[pred]).abs().groupby(p["fold"]).mean()


def fig_folds():
    allp = pd.read_parquet(ROOT / "results" / "predictions.parquet")
    old = fold_mae(pd.read_parquet(OLD_PREDS), "qty")
    series = [("old", "Önceki final (LightGBM)", old)] + [
        (m, LABELS[m].split(": ")[-1], fold_mae(allp[allp["model"] == m])) for m in ("ensemble", "ensemble_total", "stock")]
    names = ["Kat 1\n17 Eyl – 14 Eki", "Kat 2\n15 Eki – 11 Kas", "Kat 3\n12 Kas – 9 Ara"]
    fig, ax = plt.subplots(figsize=(9.6, 4.6), facecolor=SURF)
    style(ax, xgrid=False)
    w = 0.2
    for j, (m, lab, v) in enumerate(series):
        xs = [i + (j - 1.5) * (w + 0.01) for i in range(3)]
        ax.bar(xs, v.values, w, label=lab, **bar_style(m))
        for x, y in zip(xs, v.values):
            ax.text(x, y + 0.5, f"{y:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(3), names)
    ax.set_ylim(0, max(s[2].max() for s in series) * 1.28)
    ax.set_ylabel("MAE (adet/gün)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("Test katı bazında günlük MAE — toplam için ayarlı çıktılar (stock, ensemble_total) ensemble'dan yüksek",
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


def spread(ys: list[float], gap: float) -> list[float]:
    """Etiketlerin y konumlarını (görüntü birimi) en az `gap` aralıkla açar; sıra korunur."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for k in range(1, len(order)):
        i, j = order[k - 1], order[k]
        out[j] = max(out[j], out[i] + gap)
    shift = (sum(ys) - sum(out)) / len(ys)           # ortalamayı koru
    return [v + shift for v in out]


def fig_bias():
    allp = pd.read_parquet(ROOT / "results" / "predictions.parquet")
    p = allp[allp["model"].isin(["stock", "ensemble", "ensemble_total"])]
    wide = p.pivot_table(index="date", columns="model", values="pred", aggfunc="sum")
    y = allp[allp["model"] == "ensemble"].groupby("date")["y"].sum()
    day = pd.DataFrame({"y": y, "stock": wide["stock"], "tot": wide["ensemble_total"], "ens": wide["ensemble"]})
    g = day.resample("W-SUN")
    wk = g.sum()[g.size() == 7]                      # yalnızca tam haftalar
    fig, ax = plt.subplots(figsize=(10.4, 5.0), facecolor=SURF)
    style(ax, xgrid=False)
    ax.plot(wk.index, wk["ens"], color=GRAY, lw=2, marker="o", ms=5, zorder=2)
    ax.plot(wk.index, wk["tot"], color=ORANGE, lw=2, marker="o", ms=5, zorder=3)
    ax.plot(wk.index, wk["y"], color=INK, lw=2, marker="o", ms=6, zorder=4)
    ax.plot(wk.index, wk["stock"], color=BLUE, lw=3.2, marker="o", ms=7, zorder=5)
    last = wk.index[-1]
    r = {c: day[c].sum() / day["y"].sum() for c in ["stock", "tot", "ens"]}   # 84 test gününün tamamı
    ends = [("y", "Gerçek satış", INK), ("stock", f"stock — stok çıktısı (toplamın %{r['stock']*100:.0f}'i)", BLUE),
            ("tot", f"ensemble_total — önceki stok çıktısı (%{r['tot']*100:.0f})", ORANGE),
            ("ens", f"ensemble — günlük çıktı (%{r['ens']*100:.0f})", MUTED)]
    ys = [wk[c].iloc[-1] for c, _, _ in ends]
    span = wk[["y", "stock", "tot", "ens"]].to_numpy().max()
    pos = spread(ys, span * 0.075)
    for (col, lab, c), yy, yl in zip(ends, ys, pos):
        ax.annotate(lab, (last, yy), xytext=(last + pd.Timedelta(days=3), yl), textcoords="data", fontsize=8.8,
                    color=c, va="center", fontweight="bold" if col in ("stock", "y") else "normal",
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8, shrinkA=0, shrinkB=3))
    ax.set_xlim(wk.index[0] - pd.Timedelta(days=3), last + pd.Timedelta(days=50))
    ax.set_xticks(wk.index[::2])
    ax.xaxis.set_major_formatter(__import__("matplotlib.dates").dates.DateFormatter("%d.%m.%Y"))
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace(",", "."))
    ax.set_ylabel("Haftalık toplam adet (50 ürün)", color=MUTED, fontsize=9)
    ax.set_title("Toplam talep: stock tahmini gerçek seviyeye yaklaştı; günlük çıktı ve önceki stok çıktısı hâlâ altında\n"
                 "(yüzdeler 84 test gününün toplam tahmini / toplam gerçek; yalnızca tam haftalar)",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "toplam_talep_yanlilik.png", dpi=150)


def fig_goals():
    s = pd.read_csv(ROOT / "results" / "model_comparison.csv").set_index("model")
    order = ["stock", "ensemble_total", "ensemble", "ma_28_open", "ma_28", "mm_28_open", "lightgbm", "xgboost", "random_forest"]
    s = s.loc[order]
    panels = [("Bias", "Bias (Σtahmin / Σgerçek)\nhedef: 0.90 – 1.10", 1.4),
              ("WEEK_STORE_WAPE", "WEEK_STORE_WAPE (%)\nhedef: ≤ 22", s["WEEK_STORE_WAPE"].max() * 1.32),
              ("WAPE_28g", "WAPE_28g (%)\nhedef: ≤ 30", s["WAPE_28g"].max() * 1.32)]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.2), facecolor=SURF, sharey=True)
    ypos = list(range(len(order)))[::-1]
    for ax, (col, title, xmax) in zip(axes, panels):
        style(ax)
        lo, hi = GOAL[col]
        if lo is not None:
            ax.axvspan(lo, hi, color="#e6e5e1", zorder=1)
            ax.axvline(lo, color=INK, lw=1, ls="--", zorder=2)
            ax.axvline(hi, color=INK, lw=1, ls="--", zorder=2)
        else:
            ax.axvspan(0, hi, color="#e6e5e1", zorder=1)
            ax.axvline(hi, color=INK, lw=1, ls="--", zorder=2)
        for y, m in zip(ypos, order):
            v = float(s.loc[m, col])
            ok = (lo is None or v >= lo) and v <= hi
            ax.barh(y, v, height=0.62, zorder=3, **bar_style(m))
            fmt = f"{v:.2f}" if col == "Bias" else f"{v:.1f}"
            ax.text(v + xmax * 0.015, y, f"{fmt} {'✔' if ok else '✘'}", va="center", fontsize=9,
                    color=INK if ok else MUTED, fontweight="bold" if ok else "normal", zorder=4,
                    bbox=dict(facecolor=SURF, edgecolor="none", pad=1.2, alpha=0.92))
        ax.set_xlim(0, xmax)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    axes[0].set_yticks(ypos, [SHORT[m] for m in order])
    for lab in axes[0].get_yticklabels():
        if lab.get_text() in ("stock", "ensemble", "ensemble_total"):
            lab.set_fontweight("bold")
            lab.set_color(INK)
    fig.suptitle("Tur 3 hedefleri (test, 3 kat × 28 gün): gri bant = hedef bölgesi, ✔ hedef tutuyor, ✘ tutmuyor — "
                 "WAPE_28g ≤ 30 hiçbir modelde tutmuyor", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "hedef_karsilastirma.png", dpi=150)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_comparison()
    fig_total_error()
    fig_tradeoff()
    fig_folds()
    fig_steps()
    fig_bias()
    fig_goals()
    print("Kaydedildi:", *sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
