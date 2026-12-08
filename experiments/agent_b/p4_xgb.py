"""Faz 4: XGBoost — en iyi kayıp (tweedie 1.9) + yarı ömür 180 ağırlık, hafif ayar."""
from common import CFG, load_daily, make_weight, run

daily = load_daily()
xp = {k: v for k, v in CFG["models"]["xgboost"].items() if k != "tweedie_variance_power"}
W = make_weight(half_life=180)

run("xgb tweedie1.5 (mevcut ayar)", dict(xp, objective="reg:tweedie", tweedie_variance_power=1.5), "xgboost", daily=daily)
run("xgb tweedie1.9 hl=180", dict(xp, objective="reg:tweedie", tweedie_variance_power=1.9), "xgboost",
    weight=W, daily=daily)
run("xgb absoluteerror hl=180", dict(xp, objective="reg:absoluteerror"), "xgboost", weight=W, daily=daily)
run("xgb tweedie1.9 hl=180 d6 lr.03 n1000 mcw5",
    dict(xp, objective="reg:tweedie", tweedie_variance_power=1.9, max_depth=6, learning_rate=0.03,
         n_estimators=1000, min_child_weight=5, subsample=0.8), "xgboost", weight=W, daily=daily)
