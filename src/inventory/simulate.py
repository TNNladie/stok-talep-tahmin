"""Haftalık periyodik gözden geçirmeli stok simülasyonu: tahmin yöntemlerinin stok sonuçlarına etkisi.

Her origin (pazartesi) bir gözden geçirmedir: sipariş = order_up_to - stok pozisyonu. Sipariş tedarik süresi sonunda
(7 gün = 1 hafta) gelir; ilk gözden geçirmede stok order_up_to düzeyindedir. Haftalık talep gerçek satış adedidir,
karşılanamayan talep kaybolur. Kalıntı std. doğrulama tahminlerinden alınır (test hatası kullanılmaz).

    python -m src.inventory.simulate
"""
import argparse

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.inventory.policy import recommend

MODELS = ["lgbm_ens", "mmed_8", "ma_8", "croston_sba"]
SERVICE_LEVELS = [0.90, 0.95, 0.98]
C_MODEL = {"lgbm_ens": "#0072B2", "mmed_8": "#E69F00", "ma_8": "#009E73", "croston_sba": "#CC79A7"}


def residual_std_by_item(val_preds: pd.DataFrame, model: str) -> pd.Series:
    """Bir modelin doğrulama h=1 tahmin hatalarının (y - pred) ürün bazında standart sapması."""
    d = val_preds[(val_preds["model"] == model) & (val_preds["h"] == 1)].dropna(subset=["y"])
    if d.empty:
        raise ValueError(f"Doğrulama tahminlerinde model yok: {model}")
    s = (d["y"] - d["pred"]).groupby(d["item_id"]).std()
    return s.fillna(s.mean()).fillna(0.0)


def _inv(cfg: dict) -> dict:
    return cfg.get("inventory", cfg)


def simulate_policy(actual: pd.DataFrame, forecasts: pd.DataFrame, residual_std: pd.Series, cfg: dict) -> pd.DataFrame:
    """Tek bir modelin tahminleriyle ürün bazında simülasyon.

    actual: item_id, week, qty. forecasts: tek model; origin, item_id, week, h, pred (ardışık haftalık origin'ler).
    Dönüş: ürün başına fill_rate, stockout_weeks, avg_on_hand, total_ordered, demand, served, lost.
    """
    inv = _inv(cfg)
    lt_days, rv_days, sl = inv["lead_time_days"], inv["review_period_days"], inv["service_level"]
    lt_weeks = max(1, int(round(lt_days / 7)))
    origins = sorted(pd.to_datetime(forecasts["origin"]).unique())
    gaps = np.diff(np.array(origins, dtype="datetime64[D]")).astype(int)
    if len(gaps) and not (gaps == 7).all():
        raise ValueError("Simülasyon için origin'ler ardışık haftalık olmalı")
    demand = actual.assign(week=pd.to_datetime(actual["week"])).set_index(["item_id", "week"])["qty"]
    rows = []
    for item, f in forecasts.groupby("item_id"):
        f = f.assign(origin=pd.to_datetime(f["origin"])).sort_values(["origin", "h"])
        sigma = float(residual_std.get(item, residual_std.mean()))
        on_hand, pipeline = 0.0, {}
        served = lost = ordered = 0.0
        stockouts, levels, dem_total = 0, [], 0.0
        for k, (o, g) in enumerate(f.groupby("origin")):
            on_hand += pipeline.pop(k, 0.0)
            rec = recommend(g["pred"].to_numpy(), sigma, 0.0, lt_days, rv_days, sl)
            if k == 0:
                on_hand = rec.order_up_to  # başlangıç stoku
            q = max(0.0, rec.order_up_to - (on_hand + sum(pipeline.values())))
            if q > 0:
                pipeline[k + lt_weeks] = pipeline.get(k + lt_weeks, 0.0) + q
                ordered += q
            d = float(demand.get((item, o + pd.Timedelta(days=7)), 0.0))
            sold = min(on_hand, d)
            served += sold
            lost += d - sold
            stockouts += int(d > on_hand)
            on_hand -= sold
            dem_total += d
            levels.append(on_hand)
        rows.append(
            {
                "item_id": item,
                "demand": dem_total,
                "served": served,
                "lost": lost,
                "fill_rate": served / dem_total if dem_total > 0 else 1.0,
                "stockout_weeks": stockouts,
                "avg_on_hand": float(np.mean(levels)),
                "total_ordered": ordered,
            }
        )
    return pd.DataFrame(rows)


def compare_policies(
    actual: pd.DataFrame,
    test_preds: pd.DataFrame,
    val_preds: pd.DataFrame,
    cfg: dict,
    models: list[str] | None = None,
    service_levels: list[float] | None = None,
) -> pd.DataFrame:
    """Model x hizmet düzeyi özet tablosu.

    Sütunlar: model, service_level, mean_fill_rate (ürün ortalaması), total_stockout_weeks, mean_avg_on_hand (ürün
    ortalaması), stock_per_unit_served (toplam ort. stok / haftalık ortalama karşılanan talep = "kaç haftalık talep kadar
    stok"), fill_rate_total (toplam karşılanan / toplam talep), total_demand, total_ordered.
    Doğrulama tahmini olmayan modeller atlanır ve uyarı yazılır.
    """
    inv = dict(_inv(cfg))
    n_weeks = test_preds["origin"].nunique()
    out = []
    for m in models or MODELS:
        if not ((test_preds["model"] == m).any() and (val_preds["model"] == m).any()):
            print(f"UYARI: {m} için test/doğrulama tahmini yok, atlandı")
            continue
        sd = residual_std_by_item(val_preds, m)
        f = test_preds[test_preds["model"] == m]
        for sl in service_levels or SERVICE_LEVELS:
            r = simulate_policy(actual, f, sd, {**inv, "service_level": sl})
            out.append(
                {
                    "model": m,
                    "service_level": sl,
                    "mean_fill_rate": r["fill_rate"].mean(),
                    "fill_rate_total": r["served"].sum() / r["demand"].sum(),
                    "total_stockout_weeks": int(r["stockout_weeks"].sum()),
                    "mean_avg_on_hand": r["avg_on_hand"].mean(),
                    "stock_per_unit_served": r["avg_on_hand"].sum() / (r["served"].sum() / n_weeks),
                    "total_demand": r["demand"].sum(),
                    "total_ordered": r["total_ordered"].sum(),
                }
            )
    return pd.DataFrame(out)


def plot_tradeoff(summary: pd.DataFrame, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for m, g in summary.groupby("model", sort=False):
        g = g.sort_values("service_level")
        ax.plot(g["mean_avg_on_hand"], 100 * g["mean_fill_rate"], marker="o", lw=2, color=C_MODEL.get(m), label=m)
        for _, r in g.iterrows():
            ax.annotate(f"{r['service_level']:.0%}", (r["mean_avg_on_hand"], 100 * r["mean_fill_rate"]),
                        textcoords="offset points", xytext=(4, -10), fontsize=7, color="#555555")
    ax.set_xlabel("Ürün başına ortalama eldeki stok (adet)")
    ax.set_ylabel("Ortalama karşılama oranı (%)")
    ax.set_title("Stok dengesi: hedef hizmet düzeyi %90 / %95 / %98 için karşılama oranı ve ortalama stok")
    ax.title.set_fontsize(10)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Tahmin yöntemi", frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(results_dir=None, fig_dir=None, weekly: pd.DataFrame | None = None, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    res = results_dir or ROOT / "results"
    fig = fig_dir or ROOT / "reports" / "figures"
    if weekly is None:
        weekly = pd.read_parquet(ROOT / cfg["data"]["weekly_path"])
    test = pd.read_parquet(res / "predictions_test.parquet")
    val = pd.read_parquet(res / "predictions_validation.parquet")
    summary = compare_policies(weekly, test, val, cfg)
    summary.round(4).to_csv(res / "stok_simulasyonu.csv", index=False)
    plot_tradeoff(summary, fig / "stok_dengesi.png")
    return summary


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    s = run()
    print(s.round(3).to_string(index=False))
