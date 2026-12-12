"""Test sonuçlarından rapor şekillerini üretir (reports/figures, 150 dpi, Türkçe etiketler)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import ROOT, load_config  # noqa: E402
from src.evaluation.backtest import evaluate  # noqa: E402
from src.models import gbm  # noqa: E402

FIG = ROOT / "reports" / "figures"
RES = ROOT / "results"
# Okabe-Ito (renk körü dostu)
C_MODEL, C_BASE, C_ACT, C_ALT = "#0072B2", "#E69F00", "#444444", "#009E73"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def _best_baseline(overall: pd.DataFrame, model: str) -> str:
    return overall[overall["model"] != model].sort_values("WAPE").iloc[0]["model"]


def fig_karsilastirma(overall: pd.DataFrame, model: str) -> None:
    df = overall.sort_values("WAPE", ascending=False).reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(y + 0.2, df["WAPE"], 0.4, color=C_MODEL, label="Haftalık WAPE (%)")
    ax.barh(y - 0.2, df["WAPE_4w"], 0.4, color=C_BASE, label="4 haftalık toplam WAPE (%)")
    for i, r in df.iterrows():
        ax.text(r["WAPE"] + 0.5, i + 0.2, f"{r['WAPE']:.1f}", va="center", fontsize=8)
        ax.text(r["WAPE_4w"] + 0.5, i - 0.2, f"{r['WAPE_4w']:.1f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([("► " + m) if m == model else m for m in df["model"]])
    ax.set_xlabel("Hata (%) — düşük daha iyi", labelpad=4)
    ax.set_title("Test dönemi: model ve temel yöntemlerin karşılaştırması")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "model_karsilastirma.png")
    plt.close(fig)


def fig_ornekler(weekly: pd.DataFrame, preds: pd.DataFrame, model: str, best: str) -> None:
    items = pd.read_parquet(ROOT / load_config()["data"]["items_path"]).set_index("item_id")
    tot = weekly.groupby("item_id")["qty"].sum().sort_values(ascending=False)
    high = list(tot.index[:2])
    mid = list(tot.index[len(tot) // 2 : len(tot) // 2 + 2])
    erratic = [i for i in items.sort_values("cv2", ascending=False).index if i not in high + mid][:2]
    chosen = [(i, "yüksek hacim") for i in high] + [(i, "orta hacim") for i in mid] + [(i, "düzensiz") for i in erratic]
    h1 = preds[preds["h"] == 1]
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    for ax, (item, kind) in zip(axes.ravel(), chosen):
        a = weekly[weekly["item_id"] == item]
        ax.plot(a["week"], a["qty"], color=C_ACT, lw=1.2, label="Gerçek")
        for m, col, ls, lab in ((model, C_MODEL, "-", "Model (h=1)"), (best, C_BASE, "--", f"{best} (h=1)")):
            p = h1[(h1["model"] == m) & (h1["item_id"] == item)].sort_values("week")
            ax.plot(p["week"], p["pred"], color=col, ls=ls, lw=1.6, label=lab)
        mm = preds[(preds["model"] == model) & (preds["item_id"] == item) & (preds["h"] > 1)]
        # her origin için h=1..4 tahmin yelpazesi (seyrek origin'ler)
        for o in sorted(mm["origin"].unique())[::4]:
            f = preds[(preds["model"] == model) & (preds["item_id"] == item) & (preds["origin"] == o)].sort_values("h")
            ax.plot(f["week"], f["pred"], color=C_ALT, lw=1.0, marker="o", ms=2.5, alpha=0.8)
        ax.set_title(f"{item} — {kind}", fontsize=10)
        ax.set_ylabel("Haftalık adet")
    axes[0, 0].plot([], [], color=C_ALT, marker="o", ms=2.5, label="Model h=1..4 (seçili origin'ler)")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=9, loc="lower center", ncol=4)
    fig.suptitle("Örnek ürünler: gerçek talep ve test dönemi tahminleri", fontweight="bold")
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "tahmin_ornekleri.png")
    plt.close(fig)


def fig_magaza(weekly: pd.DataFrame, preds: pd.DataFrame, model: str, best: str) -> None:
    h1 = preds[preds["h"] == 1]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    act = h1[h1["model"] == model].groupby("week")["y"].sum()
    ax.plot(act.index, act.values, color=C_ACT, lw=2, label="Gerçek")
    for m, col, ls, lab in ((model, C_MODEL, "-", "Model"), (best, C_BASE, "--", best)):
        s = h1[h1["model"] == m].groupby("week")["pred"].sum()
        ax.plot(s.index, s.values, color=col, ls=ls, lw=1.8, label=lab)
    ax.set_ylabel("100 ürünün toplam haftalık adedi")
    ax.set_title("Toplam talep: gerçek ve 1 hafta ilerisi tahminler (test dönemi)")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / "magaza_toplam.png")
    plt.close(fig)


def fig_ufuk(by_h: pd.DataFrame, model: str, best: str, best_val: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    seri = [(model, C_MODEL, "-"), (best, C_BASE, "--")]
    if best_val not in (model, best):  # en iyi test ve en iyi doğrulama temel yöntemi aynıysa tek çizgi
        seri.append((best_val, C_ALT, ":"))
    for m, col, ls in seri:
        d = by_h[by_h["model"] == m].sort_values("h")
        ax.plot(d["h"], d["WAPE"], color=col, ls=ls, marker="o", lw=2, label=m)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Tahmin ufku (hafta)")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Ufka göre hata (test dönemi)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "ufka_gore_hata.png")
    plt.close(fig)


def feature_importance(weekly: pd.DataFrame, origin: pd.Timestamp) -> pd.Series:
    """Son test origin'inde eğitilen modelin (tohum ortalaması) gain önemleri, büyükten küçüğe."""
    cfg = gbm.FINAL_CONFIG
    fm = gbm.fit_model(weekly[weekly["week"] <= origin], cfg["params"], cfg["target"], cfg["n_seeds"], **cfg["kwargs"])
    imp = np.mean([m.booster_.feature_importance("gain") for m in fm["models"]], axis=0)
    return pd.Series(imp, index=fm["cols"]).sort_values(ascending=False)


def fig_onem(imp: pd.Series) -> None:
    top = (imp / imp.sum() * 100).head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.index, top.values, color=C_MODEL)
    ax.set_xlabel("Gain önemi (toplamın %'si)")
    ax.set_title("En önemli 20 öznitelik (son test origin'inde eğitilen model)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "ozellik_onemi.png")
    plt.close(fig)


def make_all(weekly: pd.DataFrame, model: str) -> None:
    _style()
    FIG.mkdir(parents=True, exist_ok=True)
    preds = pd.read_parquet(RES / "predictions_test.parquet")
    res = evaluate(preds)
    best = _best_baseline(res["overall"], model)
    best_val = pd.read_csv(RES / "baselines_validation.csv").iloc[0]["model"]
    fig_karsilastirma(res["overall"], model)
    fig_ornekler(weekly, preds, model, best)
    fig_magaza(weekly, preds, model, best)
    fig_ufuk(res["by_h"], model, best, best_val)
    imp = feature_importance(weekly, preds["origin"].max())
    imp.to_csv(RES / "feature_importance_test.csv", header=["gain"])
    fig_onem(imp)
    print("Şekiller yazıldı:", FIG)


def make_from_predictions(weekly: pd.DataFrame, model: str) -> None:
    """Kayıtlı tahminlerden yalnızca tahmin tabanlı şekilleri yeniden çizer (model eğitmez)."""
    _style()
    FIG.mkdir(parents=True, exist_ok=True)
    preds = pd.read_parquet(RES / "predictions_test.parquet")
    res = evaluate(preds)
    best = _best_baseline(res["overall"], model)
    best_val = pd.read_csv(RES / "baselines_validation.csv").iloc[0]["model"]
    fig_ornekler(weekly, preds, model, best)
    fig_ufuk(res["by_h"], model, best, best_val)
