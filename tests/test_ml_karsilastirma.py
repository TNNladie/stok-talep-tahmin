"""Random Forest / XGBoost tahmincileri ve MAPE testleri."""
import numpy as np

from src.data.demo import make_demo_weekly
from src.evaluation.backtest import run_backtest
from src.evaluation.metrics import mape
from src.ml_karsilastirma import compare, random_forest, sk_forecaster, xgboost


def test_mape_skips_zero_sales():
    assert np.isclose(mape([100, 50, 0], [110, 40, 5]), 15.0)
    assert np.isnan(mape([0, 0], [1, 2]))


def test_models_ignore_future_and_are_valid():
    w = make_demo_weekly(n_items=4)
    origin = w["week"].unique()[80]
    fcs = {"rf": sk_forecaster(random_forest), "xgb": sk_forecaster(xgboost)}
    a = run_backtest(w, fcs, [origin], 4)
    bad = w.copy()
    bad.loc[bad["week"] > origin, ["qty", "store_qty", "n_orders"]] = 10**6
    b = run_backtest(bad, fcs, [origin], 4)
    assert np.isfinite(a["pred"]).all() and (a["pred"] >= 0).all()
    np.testing.assert_allclose(a["pred"], b["pred"])  # gelecek veri tahmini değiştirmemeli
    assert {"MAE", "RMSE", "MAPE", "WAPE"} <= set(compare(a).columns)
