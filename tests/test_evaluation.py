"""Değerlendirme katmanı ve temel yöntemlerin testleri."""
import numpy as np
import pandas as pd

from src.data.demo import make_demo_weekly
from src.evaluation.backtest import evaluate, origins_from_config, run_backtest
from src.evaluation.metrics import bias, mae, mase, rmse, total_wape, wape
from src.models.baselines import BASELINES, moving_average, naive

H = 4


def test_metrics_hand_computed():
    y, p = np.array([10.0, 20.0, 0.0]), np.array([12.0, 15.0, 3.0])
    assert np.isclose(mae(y, p), 10 / 3)
    assert np.isclose(rmse(y, p), np.sqrt((4 + 25 + 9) / 3))
    assert np.isclose(wape(y, p), 100 * 10 / 30)
    assert np.isclose(bias(y, p), 30 / 30)
    assert np.isclose(mase(y, p, np.array([2.0, 5.0, 0.0])), np.mean([1.0, 1.0]))
    assert np.isclose(wape([1, np.nan, 3], [2, 5, 3]), 100 * 1 / 4)


def test_total_wape():
    df = pd.DataFrame(
        {
            "model": "m",
            "origin": 1,
            "item_id": "a",
            "y": [10.0, 0.0, 10.0, 0.0],
            "pred": [0.0, 10.0, 0.0, 10.0],
        }
    )
    assert np.isclose(wape(df["y"], df["pred"]), 200.0)
    assert np.isclose(total_wape(df), 100 * abs(20 - 20) / 20)


def test_origins_respect_horizon():
    weeks = pd.Series(pd.date_range("2010-01-04", periods=20, freq="W-MON"))
    per = [{"start": "2010-03-01", "end": "2011-01-01"}]
    o = origins_from_config(weeks, per, H, 1)
    assert o[0] == pd.Timestamp("2010-03-01")
    assert o[-1] == weeks.iloc[-1 - H]
    assert len(origins_from_config(weeks, per, H, 2)) == (len(o) + 1) // 2


def test_backtest_no_leakage():
    weekly = make_demo_weekly(n_items=3, n_weeks=70)
    origins = [pd.Timestamp("2010-12-06"), pd.Timestamp("2011-01-03")]
    seen = []

    def checker(history, future):
        seen.append(1)
        assert history["week"].max() in origins
        assert "qty" not in future.columns and "store_qty" not in future.columns
        assert set(future.columns) == {"item_id", "week", "h"}
        assert (future["week"] > history["week"].max()).all()
        return np.zeros(len(future))

    res = run_backtest(weekly, {"chk": checker}, origins, H)
    assert len(seen) == 2
    assert len(res) == 2 * 3 * H
    assert set(res.columns) == {"model", "origin", "item_id", "week", "h", "y", "pred", "scale"}
    assert res["y"].notna().all() and (res["scale"] > 0).all()


def test_baselines_unaffected_by_future_values():
    weekly = make_demo_weekly(n_items=4, n_weeks=80)
    origin = weekly["week"].sort_values().unique()[60]
    origin = pd.Timestamp(origin)
    bad = weekly.copy()
    after = bad["week"] > origin
    bad.loc[after, ["qty", "store_qty", "n_orders"]] = 1e9
    a = run_backtest(weekly, BASELINES, [origin], H)
    b = run_backtest(bad, BASELINES, [origin], H)
    assert np.allclose(a["pred"], b["pred"])
    bad.loc[after, ["qty", "store_qty", "n_orders"]] = np.nan
    c = run_backtest(bad, BASELINES, [origin], H)
    assert np.allclose(a["pred"], c["pred"])


def test_each_baseline_finite_nonnegative():
    weekly = make_demo_weekly(n_items=5, n_weeks=110)
    origin = pd.Timestamp(weekly["week"].sort_values().unique()[70])
    history = weekly[weekly["week"] <= origin]
    future = pd.DataFrame({"item_id": np.repeat(sorted(weekly["item_id"].unique()), H), "h": np.tile(np.arange(1, H + 1), 5)})
    future["week"] = origin + pd.to_timedelta(future["h"] * 7, unit="D")
    for name, fn in BASELINES.items():
        p = np.asarray(fn(history, future[["item_id", "week", "h"]]))
        assert len(p) == len(future), name
        assert np.isfinite(p).all() and (p >= 0).all(), name


def test_naive_and_ma4_by_hand():
    weeks = pd.date_range("2010-01-04", periods=6, freq="W-MON")
    df = pd.DataFrame({"week": weeks, "item_id": "a", "qty": [1.0, 2.0, 3.0, 4.0, 10.0, 6.0]})
    fw = [weeks[-1] + pd.Timedelta(weeks=1), weeks[-1] + pd.Timedelta(weeks=2)]
    future = pd.DataFrame({"item_id": ["a", "a"], "week": fw, "h": [1, 2]})
    assert np.allclose(naive()(df, future), [6.0, 6.0])
    assert np.allclose(moving_average(4)(df, future), [(3 + 4 + 10 + 6) / 4] * 2)


def test_evaluate_tables():
    weekly = make_demo_weekly(n_items=3, n_weeks=70)
    origins = [pd.Timestamp("2010-12-06"), pd.Timestamp("2011-01-03")]
    res = evaluate(run_backtest(weekly, {"naive": naive(), "ma4": moving_average(4)}, origins, H))
    assert {"WAPE", "WAPE_4w", "MASE", "Bias"} <= set(res["overall"].columns)
    assert len(res["by_h"]) == 2 * H and len(res["by_origin"]) == 4
