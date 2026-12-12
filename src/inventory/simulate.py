"""Haftalık periyodik gözden geçirmeli stok simülasyonu: tahmin yöntemlerinin stok sonuçlarına etkisi.

Her origin (pazartesi) bir gözden geçirmedir: sipariş = order_up_to - stok pozisyonu. Sipariş tedarik süresi sonunda
(7 gün = 1 hafta) gelir; ilk gözden geçirmede stok order_up_to düzeyindedir. Haftalık talep gerçek satış adedidir,
karşılanamayan talep kaybolur. Kalıntı std. doğrulama tahminlerinden alınır (test hatası kullanılmaz).

    python -m src.inventory.simulate
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import ROOT, load_config
from src.inventory.policy import quantile_curve, recommend, recommend_quantile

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


def holding_cost(on_hand: np.ndarray, price: np.ndarray, annual_rate: float) -> float:
    """Elde tutma maliyeti = sum(eldeki stok x fiyat) x yıllık oran / 52 (hafta sonu stoku, birim-hafta)."""
    return float(np.sum(np.asarray(on_hand, float) * np.asarray(price, float)) * annual_rate / 52.0)


def stockout_cost(lost: np.ndarray, price: np.ndarray, penalty_rate: float) -> float:
    """Stoksuzluk maliyeti = sum(kaybedilen adet x fiyat) x ceza oranı (kayıp marj)."""
    return float(np.sum(np.asarray(lost, float) * np.asarray(price, float)) * penalty_rate)


def _price_lookup(actual: pd.DataFrame) -> pd.Series | None:
    """(item_id, week) -> fiyat; eksik haftalar ürün içinde ileri/geri doldurulur. Fiyat sütunu yoksa None."""
    if "price" not in actual.columns:
        return None
    a = actual.assign(week=pd.to_datetime(actual["week"])).sort_values(["item_id", "week"])
    a["price"] = a.groupby("item_id")["price"].transform(lambda x: x.ffill().bfill())
    return a.set_index(["item_id", "week"])["price"]


def _lead_weeks(cfg: dict, scenario: str, items: list, n_origins: int, seed: int) -> np.ndarray:
    """(n_ürün, n_origin) sipariş başına tedarik süresi (hafta). Ortak rastgele sayılar (aynı çekiliş)."""
    inv = _inv(cfg)
    if scenario == "fixed":
        return np.full((len(items), n_origins), max(1, int(round(inv["lead_time_days"] / 7))))
    if scenario == "random_1_2w":
        lo, hi = inv.get("lead_time_random_weeks", [1, 2])
        return np.random.default_rng(seed).integers(lo, hi + 1, size=(len(items), n_origins))
    raise ValueError(f"Bilinmeyen tedarik süresi senaryosu: {scenario}")


def simulate_order_up_to(
    actual: pd.DataFrame, targets: pd.DataFrame, cfg: dict, scenario: str = "fixed", seed: int | None = None
) -> pd.DataFrame:
    """Order-up-to hedefleriyle ürün bazında simülasyon (nokta+normal ve kuantil politikaları ortak kullanır).

    targets: item_id, origin, order_up_to (ardışık haftalık origin'ler). actual: item_id, week, qty (+ price).
    Dönüş: ürün başına fill_rate, stockout_weeks, avg_on_hand, total_ordered, demand, served, lost, n_orders ve maliyetler
    (holding_cost, stockout_cost, order_cost, total_cost). Fiyat sütunu yoksa fiyat 1 alınır.
    """
    inv = _inv(cfg)
    seed = inv.get("random_seed", 42) if seed is None else seed
    rate, pen = inv.get("annual_holding_rate", 0.25), inv.get("stockout_penalty_rate", 0.5)
    fixed = inv.get("order_fixed_cost", 0.0)
    t = targets.assign(origin=pd.to_datetime(targets["origin"]))
    origins = sorted(t["origin"].unique())
    gaps = np.diff(np.array(origins, dtype="datetime64[D]")).astype(int)
    if len(gaps) and not (gaps == 7).all():
        raise ValueError("Simülasyon için origin'ler ardışık haftalık olmalı")
    demand = actual.assign(week=pd.to_datetime(actual["week"])).set_index(["item_id", "week"])["qty"]
    prices = _price_lookup(actual)
    all_items = sorted(actual["item_id"].unique())
    lt = _lead_weeks(cfg, scenario, all_items, len(origins), seed)
    rows = []
    for item, f in t.groupby("item_id"):
        f = f.sort_values("origin")
        lt_i = lt[all_items.index(item)]
        on_hand, pipeline = 0.0, {}
        served = lost = ordered = 0.0
        n_orders, stockouts, dem_total = 0, 0, 0.0
        levels, lost_l, price_l = [], [], []
        for k, (o, s_) in enumerate(zip(f["origin"], f["order_up_to"])):
            on_hand += pipeline.pop(k, 0.0)
            if k == 0:
                on_hand = s_  # başlangıç stoku
            q = max(0.0, s_ - (on_hand + sum(pipeline.values())))
            if q > 0:
                arr = k + int(lt_i[k])
                pipeline[arr] = pipeline.get(arr, 0.0) + q
                ordered += q
                n_orders += 1
            wk = o + pd.Timedelta(days=7)
            d = float(demand.get((item, wk), 0.0))
            sold = min(on_hand, d)
            served += sold
            lost += d - sold
            stockouts += int(d > on_hand)
            on_hand -= sold
            dem_total += d
            levels.append(on_hand)
            lost_l.append(d - sold)
            price_l.append(1.0 if prices is None else float(prices.get((item, wk), np.nan)))
        pr = np.array(price_l)
        pr = np.where(np.isnan(pr), np.nanmean(pr) if not np.isnan(pr).all() else 1.0, pr)
        hc, sc_, oc = holding_cost(levels, pr, rate), stockout_cost(lost_l, pr, pen), n_orders * fixed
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
                "n_orders": n_orders,
                "holding_cost": hc,
                "stockout_cost": sc_,
                "order_cost": oc,
                "total_cost": hc + sc_ + oc,
            }
        )
    return pd.DataFrame(rows)


def point_targets(forecasts: pd.DataFrame, residual_std: pd.Series, cfg: dict) -> pd.DataFrame:
    """Nokta tahmin + normal güvenlik stoku (recommend) ile (item_id, origin, order_up_to) hedefleri."""
    inv = _inv(cfg)
    rows = []
    f = forecasts.assign(origin=pd.to_datetime(forecasts["origin"])).sort_values("h")
    for (item, o), g in f.groupby(["item_id", "origin"]):
        sigma = float(residual_std.get(item, residual_std.mean()))
        rec = recommend(g["pred"].to_numpy(), sigma, 0.0, inv["lead_time_days"], inv["review_period_days"], inv["service_level"])
        rows.append({"item_id": item, "origin": o, "order_up_to": rec.order_up_to})
    return pd.DataFrame(rows)


def quantile_targets(total_q: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Koruma süresi (2 hafta) toplam talep kuantillerinden (item_id, origin, order_up_to) hedefleri.

    total_q: item_id, origin, k, q05..q95. Yalnızca k = (L+R)/7 satırları kullanılır.
    """
    inv = _inv(cfg)
    p_weeks = (inv["lead_time_days"] + inv["review_period_days"]) / 7.0
    d = total_q[total_q["k"] == round(p_weeks)]
    if d.empty:
        raise ValueError(f"Toplam kuantil tablosunda k={p_weeks} yok")
    qcols = [c for c in d.columns if c.startswith("q") and c[1:].isdigit()]
    levels = [int(c[1:]) / 100 for c in qcols]
    rows = []
    for item, o, vals in zip(d["item_id"], d["origin"], d[qcols].to_numpy()):
        rec = recommend_quantile(dict(zip(levels, vals)), inv["service_level"], 0.0, inv["lead_time_days"],
                                 inv["review_period_days"], p_weeks)
        rows.append({"item_id": item, "origin": pd.Timestamp(o), "order_up_to": rec.order_up_to})
    return pd.DataFrame(rows)


def simulate_policy(
    actual: pd.DataFrame, forecasts: pd.DataFrame, residual_std: pd.Series, cfg: dict, scenario: str = "fixed"
) -> pd.DataFrame:
    """Tek bir modelin tahminleriyle ürün bazında simülasyon (nokta tahmin + normal güvenlik stoku).

    actual: item_id, week, qty (+ price). forecasts: tek model; origin, item_id, week, h, pred (ardışık haftalık origin'ler).
    Dönüş: ürün başına fill_rate, stockout_weeks, avg_on_hand, total_ordered, demand, served, lost ve maliyet sütunları.
    """
    return simulate_order_up_to(actual, point_targets(forecasts, residual_std, cfg), cfg, scenario)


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


COST_SCENARIOS = ("fixed", "random_1_2w")
C_POLICY = {"lgbm_ens": "#0072B2", "mmed_8": "#E69F00", "ma_8": "#009E73", "croston_sba": "#CC79A7", "quantile": "#D55E00"}


def compare_costs(
    actual: pd.DataFrame,
    test_preds: pd.DataFrame,
    val_preds: pd.DataFrame,
    total_q: pd.DataFrame,
    cfg: dict,
    quantile_method: str,
    models: list[str] | None = None,
    service_levels: list[float] | None = None,
    scenarios: tuple[str, ...] = COST_SCENARIOS,
) -> pd.DataFrame:
    """Test döneminde politika x hizmet düzeyi x tedarik süresi senaryosu maliyet tablosu.

    Politikalar: point_normal (model başına nokta tahmin + normal güvenlik stoku) ve quantile (koruma süresi toplam talep
    kuantili). Sütunlar: policy, method, service_level, lead_time_scenario, fill_rate (toplam karşılanan / toplam talep),
    stockout_weeks (ürün-hafta), avg_on_hand (ürün ortalaması), holding_cost, stockout_cost, order_cost, total_cost.
    """
    inv = dict(_inv(cfg))
    levels = service_levels or inv.get("service_levels", [0.90, 0.95, 0.99])
    out = []

    def add(policy: str, method: str, sl: float, sc: str, r: pd.DataFrame) -> None:
        out.append(
            {
                "policy": policy,
                "method": method,
                "service_level": sl,
                "lead_time_scenario": sc,
                "fill_rate": r["served"].sum() / r["demand"].sum(),
                "stockout_weeks": int(r["stockout_weeks"].sum()),
                "avg_on_hand": r["avg_on_hand"].mean(),
                "holding_cost": r["holding_cost"].sum(),
                "stockout_cost": r["stockout_cost"].sum(),
                "order_cost": r["order_cost"].sum(),
                "total_cost": r["total_cost"].sum(),
            }
        )

    for sl in levels:
        c = {**inv, "service_level": sl}
        qt = quantile_targets(total_q, c)
        for sc in scenarios:
            for m in models or MODELS:
                if not ((test_preds["model"] == m).any() and (val_preds["model"] == m).any()):
                    print(f"UYARI: {m} için test/doğrulama tahmini yok, atlandı")
                    continue
                f = test_preds[test_preds["model"] == m]
                add("point_normal", m, sl, sc, simulate_policy(actual, f, residual_std_by_item(val_preds, m), c, sc))
            add("quantile", quantile_method, sl, sc, simulate_order_up_to(actual, qt, c, sc))
    return pd.DataFrame(out)


def plot_costs(costs: pd.DataFrame, path) -> None:
    """Politika ve hizmet düzeyine göre toplam maliyet; sol: sabit 1 hafta, sağ: rastgele 1-2 hafta tedarik süresi."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"fixed": "Tedarik süresi sabit: 1 hafta", "random_1_2w": "Tedarik süresi belirsiz: 1 veya 2 hafta (%50/%50)"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150, sharey=True)
    levels = sorted(costs["service_level"].unique())
    pols = list(dict.fromkeys(np.where(costs["policy"] == "quantile", "quantile", costs["method"])))
    w = 0.8 / len(pols)
    for ax, sc in zip(axes, names):
        d = costs[costs["lead_time_scenario"] == sc]
        for j, pol in enumerate(pols):
            g = d[d["policy"] == "quantile"] if pol == "quantile" else d[(d["policy"] == "point_normal") & (d["method"] == pol)]
            g = g.set_index("service_level")["total_cost"].reindex(levels)
            lab = "Kuantil politikası" if pol == "quantile" else f"Nokta+normal GS: {pol}"
            x = np.arange(len(levels)) + (j - (len(pols) - 1) / 2) * w
            ax.bar(x, g.to_numpy() / 1000, w * 0.92, color=C_POLICY.get(pol), label=lab)
        ax.set_xticks(range(len(levels)), [f"%{int(round(100 * x))}" for x in levels])
        ax.set_xlabel("Hedef hizmet düzeyi")
        ax.set_title(names[sc], fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test dönemi toplam maliyet (bin £)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(pols), frameon=False, fontsize=9)
    fig.suptitle("Maliyet karşılaştırması: elde tutma + stoksuzluk (kayıp marj) maliyeti, 100 ürün, 17 hafta", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _inverse_cdf_sampler(quantiles: dict[float, float]):
    """Ters CDF: u in (0,1) -> talep. Kuantil ızgarası içinde doğrusal, dışında `policy.quantile_curve` ile aynı normal kuyruk."""
    return lambda u: quantile_curve(quantiles, np.clip(u, 1e-6, 1 - 1e-6))


def simulate_demand_paths(
    item_quantiles: list[dict[float, float]], n_sims: int = 2000, seed: int = 42, rho: float = 0.3
) -> np.ndarray:
    """(n_sims, n_hafta) talep yolları: haftalık marjinaller kuantillerden, haftalar arası bağımlılık Gauss kopulayla.

    Kopula korelasyon matrisi AR(1) biçimindedir: Sigma[i, j] = rho ** |i - j| (artıklardan tahmin edilen ardışık hafta
    korelasyonu). rho = 0 bağımsız örneklemeye karşılık gelir.
    """
    rng = np.random.default_rng(seed)
    n = len(item_quantiles)
    idx = np.arange(n)
    sigma = float(rho) ** np.abs(idx[:, None] - idx[None, :])
    z = rng.standard_normal((n_sims, n)) @ np.linalg.cholesky(sigma).T
    u = norm.cdf(z)
    return np.column_stack([_inverse_cdf_sampler(qd)(u[:, w]) for w, qd in enumerate(item_quantiles)])


def monte_carlo_stock(
    item_quantiles: list[dict[float, float]],
    on_hand: float,
    order_up_to: float,
    n_sims: int = 2000,
    seed: int = 42,
    lead_time_weeks: int = 1,
    percentiles: tuple[float, ...] = (10, 50, 90),
    rho: float = 0.3,
) -> pd.DataFrame:
    """Ürünün sonraki haftaları için Monte Carlo stok simülasyonu (arayüz için).

    item_quantiles: her tahmin haftası için {düzey: adet} kuantil sözlüğü (örn. 4 hafta, q05 ... q95). Haftalık talep,
    tam kuantil ızgarasından normal kuyruk uzatmalı ters CDF ile, haftalar arası Gauss kopula (rho) bağımlılığıyla
    örneklenir. Başlangıçta stok = on_hand; bugün verilen sipariş max(0, order_up_to - on_hand) `lead_time_weeks` hafta
    sonra (sipariş edilen haftadan sonraki `lead_time_weeks + 1`. haftanın başında) gelir; sonraki gözden geçirme
    siparişleri dahil değildir. Karşılanamayan talep kaybolur.
    Dönüş: week (1..n), p_stockout (o hafta talep > eldeki stok olasılığı), stock_p{10,50,90} (hafta sonu stoku) ve
    p_stockout_any (sipariş geldikten sonraki herhangi bir haftada stoksuz kalma olasılığı; her satırda aynı değer).
    """
    d = simulate_demand_paths(item_quantiles, n_sims, seed, rho)
    n_weeks = d.shape[1]
    stock = np.full(n_sims, float(on_hand))
    order = max(0.0, float(order_up_to) - float(on_hand))
    any_out = np.zeros(n_sims, dtype=bool)
    rows = []
    for w in range(n_weeks):
        if w == lead_time_weeks:
            stock = stock + order
        short = d[:, w] > stock
        if w >= lead_time_weeks:
            any_out |= short
        rows.append({"week": w + 1, "p_stockout": float(np.mean(short)), **{
            f"stock_p{int(p)}": float(np.percentile(np.maximum(stock - d[:, w], 0.0), p)) for p in percentiles}})
        stock = np.maximum(stock - d[:, w], 0.0)
    out = pd.DataFrame(rows)
    out["p_stockout_any"] = float(np.mean(any_out))
    return out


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
    qpath = res / "quantile_total_test.parquet"
    if qpath.exists() and (res / "quantile_validation.csv").exists():  # kuantil politikası ve maliyet karşılaştırması
        qv = pd.read_csv(res / "quantile_validation.csv")
        method = str(qv.loc[qv["selected"], "method"].iloc[0])
        costs = compare_costs(weekly, test, val, pd.read_parquet(qpath), cfg, method)
        costs.round(4).to_csv(res / "stok_maliyet.csv", index=False)
        plot_costs(costs, fig / "maliyet_karsilastirma.png")
        print(costs.round(3).to_string(index=False))
    return summary


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    s = run()
    print(s.round(3).to_string(index=False))
