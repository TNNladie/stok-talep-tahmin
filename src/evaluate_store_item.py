"""Genelleme kontrolü (Sprint 8): Online Retail II nihai modeli, Store Item Demand verisinde yeniden ayar yapılmadan test edilir.

Kullanım: python -m src.evaluate_store_item [--stores 1 2 3] [--n-jobs 4]

Nihai yapılandırma (gbm.FINAL_CONFIG) olduğu gibi kullanılır. lgbm_ens = 0.6 lgbm + 0.2 mmed_8 + 0.2 seasonal_ma_8 topluluğu,
saf LightGBM ve temel yöntemlerin tahminlerinden doğrusal olarak kurulur (tahmin sonucu ayrı çalıştırmayla aynıdır;
LightGBM iki kez eğitilmez).
"""
import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import ROOT  # noqa: E402
from src.data.store_item import load_store_item, to_weekly  # noqa: E402
from src.evaluation.backtest import evaluate, origins_from_config  # noqa: E402
from src.models import gbm  # noqa: E402
from src.models.baselines import BASELINES  # noqa: E402
from src.models.gbm import lgbm_forecaster  # noqa: E402
from src.train_model import parallel_backtest  # noqa: E402

DATA = ROOT / "data" / "raw" / "store_item" / "train.csv"
RES = ROOT / "results"
FIG = ROOT / "reports" / "figures"
HORIZON, STEP = 4, 2
PERIODS = {
    "validation": [{"start": "2016-01-04", "end": "2016-12-26"}],
    "test": [{"start": "2017-01-02", "end": "2017-11-27"}],
}
ENS = "lgbm_ens"
PURE = "lgbm"
C_MODEL, C_BASE, C_ACT, C_ALT = "#0072B2", "#E69F00", "#444444", "#009E73"  # Okabe-Ito


def ensemble_from_members(preds: pd.DataFrame, weights: dict[str, float], name: str = ENS) -> pd.DataFrame:
    """Üye tahminlerinden (model sütunu: lgbm ve temel yöntemler) ağırlıklı topluluk satırlarını kurar."""
    key = ["origin", "item_id", "h"]
    tot = float(sum(weights.values()))
    members = {m: preds[preds["model"] == m].set_index(key) for m in weights}
    base = members[PURE]
    out = base.copy()
    out["pred"] = sum(w / tot * members[m]["pred"].reindex(base.index) for m, w in weights.items())
    out = out.reset_index()
    out["model"] = name
    return out[preds.columns]


def run_split(weekly: pd.DataFrame, split: str, n_jobs: int) -> pd.DataFrame:
    """Bir bölünmede (validation/test) temel yöntemleri, saf LightGBM'i ve topluluğu çalıştırır."""
    origins = origins_from_config(weekly["week"], PERIODS[split], HORIZON, STEP)
    cfg = gbm.FINAL_CONFIG
    fcs = {
        **BASELINES,
        PURE: lgbm_forecaster(cfg["params"], cfg["target"], cfg.get("n_seeds", 1), **cfg.get("kwargs", {})),
    }
    t0 = time.time()
    preds = parallel_backtest(weekly, fcs, origins, HORIZON, n_jobs)
    ens = ensemble_from_members(preds, cfg["ensemble"])
    preds = pd.concat([preds, ens], ignore_index=True)
    preds["split"] = split
    print(f"{split}: {len(origins)} origin, {weekly['item_id'].nunique()} seri, {time.time() - t0:.0f} sn", flush=True)
    return preds


def block_bootstrap_diff(
    preds: pd.DataFrame, model: str, ref: str, metric: str = "WAPE", block: int = 3, reps: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Origin'ler üzerinde dairesel blok bootstrap ile (model - ref) hata farkı (yüzde puan) ve %95 aralığı.

    metric="WAPE": haftalık satır hatası; "WAPE_4w": (origin, seri) başına 4 haftalık toplam hatası.
    """
    d = preds[preds["model"].isin([model, ref])].copy()
    if metric == "WAPE_4w":
        d = d.groupby(["model", "origin", "item_id"], as_index=False)[["y", "pred"]].sum()
    d["ae"] = (d["y"] - d["pred"]).abs()
    per = d.groupby(["origin", "model"]).agg(ae=("ae", "sum"), y=("y", "sum")).unstack("model")
    n = len(per)
    ae_m, ae_r, y = per["ae"][model].to_numpy(), per["ae"][ref].to_numpy(), per["y"][model].to_numpy()
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    diffs = np.empty(reps)
    for r in range(reps):
        starts = rng.integers(0, n, n_blocks)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        diffs[r] = 100 * (ae_m[idx].sum() - ae_r[idx].sum()) / y[idx].sum()
    point = 100 * (ae_m.sum() - ae_r.sum()) / y.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    wins = int((ae_m < ae_r).sum())
    return {"metric": metric, "model": model, "ref": ref, "diff": point, "ci_low": lo, "ci_high": hi,
            "p_boot": float(min(1.0, 2 * min((diffs >= 0).mean(), (diffs <= 0).mean()))), "origin_wins": wins, "n_origins": n}


def fig_karsilastirma(overall: pd.DataFrame) -> None:
    """Test dönemi WAPE ve WAPE_4w çubuk grafiği."""
    df = overall.sort_values("WAPE", ascending=False).reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.barh(y + 0.2, df["WAPE"], 0.4, color=C_MODEL, label="Haftalık WAPE (%)")
    ax.barh(y - 0.2, df["WAPE_4w"], 0.4, color=C_BASE, label="4 haftalık toplam WAPE (%)")
    for i, r in df.iterrows():
        ax.text(r["WAPE"] + 0.2, i + 0.2, f"{r['WAPE']:.1f}", va="center", fontsize=8)
        ax.text(r["WAPE_4w"] + 0.2, i - 0.2, f"{r['WAPE_4w']:.1f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([("► " + m) if m in (ENS, PURE) else m for m in df["model"]])
    ax.set_xlabel("Hata (%) — düşük daha iyi", labelpad=4)
    ax.set_title("Kontrol seti (Store Item), test dönemi: model ve temel yöntemler")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "kontrol_seti_karsilastirma.png", dpi=150)
    plt.close(fig)


def fig_ornek(weekly: pd.DataFrame, preds: pd.DataFrame, best: str) -> None:
    """Hacme göre düşük / orta / yüksek 3 seri: gerçek haftalık satış ile h=1 tahminleri (test)."""
    origins = sorted(preds["origin"].unique())
    t0 = pd.Timestamp(origins[0])
    vol = weekly[weekly["week"] > t0].groupby("item_id")["qty"].mean().sort_values()
    items = [vol.index[0], vol.index[len(vol) // 2], vol.index[-1]]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for ax, it in zip(axes, items):
        act = weekly[(weekly["item_id"] == it) & (weekly["week"] >= t0 - pd.Timedelta(weeks=8))]
        ax.plot(act["week"], act["qty"], color=C_ACT, lw=1.4, label="Gerçek")
        for m, c, ls in ((ENS, C_MODEL, "-"), (best, C_BASE, "--")):
            p = preds[(preds["model"] == m) & (preds["item_id"] == it) & (preds["h"] == 1)].sort_values("week")
            ax.plot(p["week"], p["pred"], color=c, lw=1.2, ls=ls, marker="o", ms=3, label=f"{m} (h=1)")
        ax.set_title(f"{it} (haftalık ortalama {vol[it]:.0f})", loc="left")
        ax.set_ylabel("Haftalık satış")
    axes[0].legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    axes[-1].set_xlabel("Hafta (test dönemi; her iki haftada bir origin)")
    fig.tight_layout()
    fig.savefig(FIG / "kontrol_seti_ornek.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stores", type=int, nargs="*", default=None, help="yalnızca bu mağazalar (varsayılan: hepsi)")
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    raw = load_store_item(DATA)
    if a.stores:
        raw = raw[raw["store"].isin(a.stores)]
    weekly = to_weekly(raw)
    print(f"Haftalık tablo: {len(weekly)} satır, {weekly['item_id'].nunique()} seri, "
          f"{weekly['week'].min().date()} .. {weekly['week'].max().date()}", flush=True)
    t0 = time.time()
    out: dict[str, pd.DataFrame] = {}
    for split in ("validation", "test"):
        preds = run_split(weekly, split, a.n_jobs)
        out[split] = preds
        ov = evaluate(preds)["overall"].round(3)
        ov.to_csv(RES / f"store_item_{split}.csv", index=False)
        print(f"\n== {split} ==\n{ov.to_string(index=False)}", flush=True)
    test = out["test"]
    ov = evaluate(test)["overall"]
    base = ov[~ov["model"].isin([ENS, PURE])]
    comps = [block_bootstrap_diff(test, ENS, base.sort_values("WAPE").iloc[0]["model"], "WAPE"),
             block_bootstrap_diff(test, ENS, base.sort_values("WAPE_4w").iloc[0]["model"], "WAPE_4w"),
             block_bootstrap_diff(test, ENS, PURE, "WAPE"),
             block_bootstrap_diff(test, PURE, base.sort_values("WAPE").iloc[0]["model"], "WAPE"),
             block_bootstrap_diff(test, PURE, base.sort_values("WAPE_4w").iloc[0]["model"], "WAPE_4w")]
    sig = pd.DataFrame(comps).round(3)
    sig.to_csv(RES / "store_item_significance.csv", index=False)
    print("\n== anlamlılık (blok bootstrap, 2000 tekrar) ==\n" + sig.to_string(index=False))
    fig_karsilastirma(ov)
    fig_ornek(weekly, test, comps[0]["ref"])
    print(f"\nToplam süre: {time.time() - t0:.0f} sn, seri sayısı: {weekly['item_id'].nunique()}")


if __name__ == "__main__":
    main()
