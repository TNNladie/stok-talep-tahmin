"""Kuantil tahmin, kuantil tabanlı stok politikası ve maliyet testleri."""
import numpy as np
import pandas as pd

from src.data.demo import make_demo_weekly
from src.inventory.policy import empirical_tail_quantile, quantile_at, quantile_curve, recommend_quantile
from src.inventory.simulate import holding_cost, monte_carlo_stock, simulate_demand_paths, simulate_policy, stockout_cost
from src.models.quantile import (
    QCOLS,
    QUANTILES,
    coverage,
    finalize_quantiles,
    lgbm_quantile_forecast,
    pinball_loss,
    residual_quantile_forecast,
)


def test_finalize_monotone_nonnegative():
    a = np.array([[5.0, -1.0, 3.0, 9.0, 2.0, 7.0, 8.0]])
    f = finalize_quantiles(a)
    assert (np.diff(f, axis=1) >= 0).all() and (f >= 0).all()


def test_pinball_hand_example():
    # y=10; q=0.1 tahmin 8 (y>pred: 0.1*2=0.2); q=0.9 tahmin 12 (y<pred: 0.1*2=0.2) -> (0.2+0.2)/2/10
    assert np.isclose(pinball_loss(np.array([10.0]), np.array([[8.0, 12.0]]), (0.1, 0.9)), 0.02)
    # mükemmel tahmin -> 0
    assert pinball_loss(np.array([4.0, 6.0]), np.array([[4.0, 4.0], [6.0, 6.0]]), (0.1, 0.9)) == 0.0


def test_coverage():
    y = np.array([1.0, 5.0, 10.0, 20.0])
    assert coverage(y, np.array([0, 0, 0, 0.0]), np.array([5, 5, 5, 5.0])) == 0.5


def test_recommend_quantile_interpolation():
    q = {0.5: 60.0, 0.9: 100.0, 0.95: 120.0}
    assert np.isclose(quantile_at(q, 0.925), 110.0)
    r = recommend_quantile(q, 0.925, on_hand=30.0)
    assert np.isclose(r.order_up_to, 110.0) and np.isclose(r.safety_stock, 50.0) and np.isclose(r.order_qty, 80.0)
    # %99 için normal kuyruk uzatması: %95'in üstünde ve monoton
    assert quantile_at(q, 0.99) > 120.0 > quantile_at(q, 0.95) - 1e-9
    assert recommend_quantile(q, 0.9, on_hand=500.0).order_qty == 0.0


def test_recommend_quantile_protection_period_must_match():
    import pytest

    with pytest.raises(ValueError):
        recommend_quantile({0.5: 1.0, 0.9: 2.0}, 0.9, 0.0, total_weeks=4.0)


def test_monte_carlo_reproducible():
    qw = [{0.05: 0.0, 0.5: 10.0, 0.95: 30.0}] * 4
    a = monte_carlo_stock(qw, on_hand=15.0, order_up_to=40.0, n_sims=500, seed=3)
    b = monte_carlo_stock(qw, on_hand=15.0, order_up_to=40.0, n_sims=500, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 4 and ((a["p_stockout"] >= 0) & (a["p_stockout"] <= 1)).all()
    assert (a["stock_p10"] <= a["stock_p50"]).all() and (a["stock_p50"] <= a["stock_p90"]).all()
    # stok hiç yoksa ve sipariş gelmiyorsa talep > 0 olasılığı yüksek
    z = monte_carlo_stock(qw, on_hand=0.0, order_up_to=0.0, n_sims=500, seed=1)
    assert z["p_stockout"].iloc[0] > 0.9


def test_cost_formulas_hand_example():
    # 100 adet x 2 £ x 0.25 / 52 ; 10 adet kayıp x 2 £ x 0.5
    assert np.isclose(holding_cost(np.array([60.0, 40.0]), np.array([2.0, 2.0]), 0.25), 200 * 0.25 / 52)
    assert np.isclose(stockout_cost(np.array([10.0]), np.array([2.0]), 0.5), 10.0)


def test_simulation_costs_consistent():
    rows, act = [], []
    weeks = pd.date_range("2011-01-03", periods=12, freq="W-MON")
    for k in range(7):
        for h in range(1, 5):
            rows.append({"origin": weeks[k], "item_id": "A", "week": weeks[k + h], "h": h, "pred": 10.0})
    act = pd.DataFrame({"item_id": "A", "week": weeks, "qty": 10.0, "price": 2.0})
    cfg = {"lead_time_days": 7, "review_period_days": 7, "service_level": 0.95, "annual_holding_rate": 0.25,
           "stockout_penalty_rate": 0.5, "order_fixed_cost": 0}
    r = simulate_policy(act, pd.DataFrame(rows), pd.Series({"A": 0.0}), cfg)
    assert np.isclose(r["total_cost"].iloc[0], r["holding_cost"].iloc[0] + r["stockout_cost"].iloc[0])
    assert r["lost"].iloc[0] == 0.0 and r["stockout_cost"].iloc[0] == 0.0
    assert r["holding_cost"].iloc[0] > 0


def test_lgbm_and_residual_quantiles_on_demo():
    w = make_demo_weekly(n_items=4, n_weeks=70)
    origin = w["week"].max() - pd.Timedelta(weeks=4)
    hist = w[w["week"] <= origin]
    items = hist["item_id"].unique()
    fut = pd.DataFrame({"item_id": np.repeat(items, 4), "h": np.tile(np.arange(1, 5), len(items))})
    fut["week"] = origin + pd.to_timedelta(fut["h"] * 7, unit="D")
    q, tot = lgbm_quantile_forecast(hist, fut[["item_id", "week", "h"]])
    assert q.shape == (len(fut), len(QUANTILES)) and (np.diff(q, axis=1) >= 0).all() and (q >= 0).all()
    assert set(tot) == {2, 4} and (tot[2][QCOLS].to_numpy() >= 0).all()
    # artık yöntemi: sentetik kalibrasyon tahminleri
    rng = np.random.default_rng(0)
    cal = []
    for k in range(40):
        for it in items:
            for h in range(1, 5):
                o = pd.Timestamp("2010-06-07") + pd.Timedelta(weeks=k)
                cal.append({"origin": o, "item_id": it, "week": o + pd.Timedelta(weeks=h), "h": h,
                            "y": 10 + rng.normal(0, 2), "pred": 10.0, "scale": 2.0})
    pt = fut.assign(origin=pd.Timestamp("2011-06-06"), pred=10.0, scale=2.0)
    wk, td = residual_quantile_forecast(pt, pd.DataFrame(cal))
    assert (np.diff(wk[QCOLS].to_numpy(), axis=1) >= 0).all() and (wk[QCOLS].to_numpy() >= 0).all()
    assert set(td["k"]) == {2, 4}


def test_quantile_curve_matches_quantile_at_and_extends_tails():
    q = {0.05: 0.0, 0.1: 2.0, 0.25: 5.0, 0.5: 10.0, 0.75: 20.0, 0.9: 40.0, 0.95: 60.0}
    lv = np.array([0.01, 0.07, 0.5, 0.93, 0.99, 0.999])
    got = quantile_curve(q, lv)
    assert np.allclose(got, [quantile_at(q, x) for x in lv])
    assert got[0] == 0.0 and got[4] > 60.0 and got[5] > got[4] and (np.diff(got) >= 0).all()
    # kuyruk: q90-q95 segmentinden normal ölçek
    from scipy.stats import norm
    sigma = (60 - 40) / (norm.ppf(0.95) - norm.ppf(0.9))
    assert np.isclose(quantile_at(q, 0.99), 60 + sigma * (norm.ppf(0.99) - norm.ppf(0.95)))


def test_empirical_tail_quantile_needs_enough_residuals():
    r = np.linspace(-1, 3, 600)
    assert np.isclose(empirical_tail_quantile(10.0, 2.0, r, 0.99), 10 + 2 * np.quantile(r, 0.99))
    assert empirical_tail_quantile(10.0, 2.0, r[:499], 0.99) is None


def test_copula_dependence_between_weeks():
    qw = [{0.05: 0.0, 0.25: 5.0, 0.5: 10.0, 0.75: 15.0, 0.95: 30.0}] * 3
    ind = simulate_demand_paths(qw, 20000, seed=1, rho=0.0)
    dep = simulate_demand_paths(qw, 20000, seed=1, rho=0.7)
    assert abs(np.corrcoef(ind[:, 0], ind[:, 1])[0, 1]) < 0.03
    assert np.corrcoef(dep[:, 0], dep[:, 1])[0, 1] > 0.5
    # marjinaller değişmez, toplamın yayılımı bağımlılıkla artar
    assert np.allclose(np.median(ind[:, 0]), np.median(dep[:, 0]), atol=0.5)
    assert dep.sum(1).std() > ind.sum(1).std()


def test_monte_carlo_any_stockout_probability():
    qw = [{0.05: 5.0, 0.5: 10.0, 0.95: 15.0}] * 4
    big = monte_carlo_stock(qw, on_hand=0.0, order_up_to=500.0, n_sims=500, seed=2, lead_time_weeks=1)
    assert big["p_stockout_any"].iloc[0] == 0.0  # sipariş geldikten sonra stok her hafta yeter
    small = monte_carlo_stock(qw, on_hand=0.0, order_up_to=15.0, n_sims=500, seed=2, lead_time_weeks=1)
    assert small["p_stockout_any"].iloc[0] > 0.9  # 3 haftalık talebi 15 adet karşılamaz
