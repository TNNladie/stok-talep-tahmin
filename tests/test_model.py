"""Öznitelik sızıntısı, eğitim çerçevesi ve LightGBM tahmincisinin testleri."""
import time

import numpy as np
import pandas as pd

from src.data.demo import make_demo_weekly
from src.evaluation.backtest import run_backtest
from src.features.weekly import ALL_FEATURES, _make_features, build_future_frame, build_training_frame
from src.models.gbm import ensemble_forecaster, lgbm_forecaster

H = 4
SMALL = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 20}


def _future(history: pd.DataFrame) -> pd.DataFrame:
    origin = history["week"].max()
    items = history["item_id"].unique()
    f = pd.DataFrame({"item_id": np.repeat(items, H), "h": np.tile(np.arange(1, H + 1), len(items))})
    f["week"] = origin + pd.to_timedelta(f["h"] * 7, unit="D")
    return f[["item_id", "week", "h"]]


def test_features_no_leakage():
    w = make_demo_weekly()
    anchor = w["week"].unique()[80]
    items = sorted(w["item_id"].unique())
    samples = pd.DataFrame({"item_id": items * H, "h": np.repeat(np.arange(1, H + 1), len(items))})
    samples["anchor"] = anchor
    base = _make_features(w[w["week"] <= anchor], samples)
    bad = w.copy()
    late = bad["week"] > anchor
    for c in ("qty", "n_orders", "n_customers", "store_qty", "price"):
        bad.loc[late, c] = 1e9
    corrupt = _make_features(bad, samples)  # çapadan sonraki satırlar bozuk; öznitelikler değişmemeli
    pd.testing.assert_frame_equal(base[ALL_FEATURES + ["scale"]], corrupt[ALL_FEATURES + ["scale"]])


def test_training_frame_respects_origin():
    w = make_demo_weekly()
    origin = w["week"].unique()[70]
    hist = w[w["week"] <= origin]
    tr = build_training_frame(hist, H)
    assert len(tr) > 0
    assert (tr["anchor"] + pd.to_timedelta(tr["h"] * 7, unit="D") <= origin).all()
    assert (tr["week"] <= origin).all()
    assert tr["y"].notna().all()
    fut = build_future_frame(hist, _future(hist))
    assert (fut["anchor"] == origin).all() and set(fut["h"]) == set(range(1, H + 1))
    assert set(fut.columns) == set(tr.columns) - {"y"}


def test_forecaster_finite_nonnegative():
    w = make_demo_weekly()
    hist = w[w["week"] <= w["week"].unique()[85]]
    fut = _future(hist)
    fns = (
        lgbm_forecaster(SMALL, "scaled"),
        lgbm_forecaster(SMALL, "log", item_cat=True),
        lgbm_forecaster({**SMALL, "objective": "poisson"}, "raw"),
    )
    for fn in fns:
        p = np.asarray(fn(hist, fut))
        assert len(p) == len(fut) and np.isfinite(p).all() and (p >= 0).all()
    ens = ensemble_forecaster({"a": lgbm_forecaster(SMALL), "b": lambda h, f: np.zeros(len(f))}, {"a": 0.5, "b": 0.5})
    assert len(ens(hist, fut)) == len(fut)


def test_backtest_end_to_end_fast():
    w = make_demo_weekly()
    weeks = w["week"].unique()
    origins = [weeks[80], weeks[90]]
    t0 = time.time()
    preds = run_backtest(w, {"lgbm": lgbm_forecaster(SMALL, "scaled", n_seeds=1)}, origins, H)
    assert time.time() - t0 < 20
    assert len(preds) == len(origins) * w["item_id"].nunique() * H
    assert np.isfinite(preds["pred"]).all()
