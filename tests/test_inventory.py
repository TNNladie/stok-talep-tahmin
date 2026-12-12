"""Sipariş politikası ve stok simülasyonu testleri."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.inventory.policy import recommend
from src.inventory.simulate import residual_std_by_item, simulate_policy

CFG = {"inventory": {"lead_time_days": 7, "review_period_days": 7, "service_level": 0.95}}


def test_policy_hand_example():
    # P = 14 gün = 2 hafta: D_P = 100 + 80; SS = z*20*sqrt(2); S = D_P + SS
    r = recommend(np.array([100, 80, 60, 40.0]), 20.0, on_hand=50.0)
    z = norm.ppf(0.95)
    assert np.isclose(r.safety_stock, z * 20 * np.sqrt(2))
    assert np.isclose(r.order_up_to, 180 + r.safety_stock)
    assert np.isclose(r.order_qty, r.order_up_to - 50)
    assert np.isclose(r.reorder_point, 100 + z * 20)
    assert r.should_order
    assert recommend(np.array([100, 80, 60, 40.0]), 20.0, on_hand=1000.0).order_qty == 0.0


def test_policy_fractional_weeks():
    r = recommend(np.array([70, 70, 70, 70.0]), 0.0, 0.0, lead_time_days=7, review_period_days=3.5)
    assert np.isclose(r.order_up_to, 70 * 1.5)


def _demo(seed=0, n_items=6, n_orig=15):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2011-01-03")
    weeks = pd.date_range(start, periods=n_orig + 5, freq="W-MON")
    rows, act = [], []
    for i in range(n_items):
        q = rng.poisson(30 + 10 * i, len(weeks)).astype(float)
        act += [(f"I{i}", w, v) for w, v in zip(weeks, q)]
        for k in range(n_orig):
            for h in range(1, 5):
                rows.append({"model": "m", "origin": weeks[k], "item_id": f"I{i}", "week": weeks[k + h], "h": h,
                             "y": q[k + h], "pred": 30 + 10 * i})
    return pd.DataFrame(act, columns=["item_id", "week", "qty"]), pd.DataFrame(rows)


def test_simulation_conservation_and_service_level():
    actual, preds = _demo()
    sd = residual_std_by_item(preds, "m")
    res = {}
    for sl in (0.80, 0.95, 0.99):
        r = simulate_policy(actual, preds, sd, {**CFG["inventory"], "service_level": sl})
        assert np.allclose(r["served"] + r["lost"], r["demand"])
        assert ((r["fill_rate"] >= 0) & (r["fill_rate"] <= 1)).all()
        res[sl] = r
    assert res[0.99]["avg_on_hand"].mean() > res[0.80]["avg_on_hand"].mean()
    assert res[0.99]["fill_rate"].mean() >= res[0.80]["fill_rate"].mean()
