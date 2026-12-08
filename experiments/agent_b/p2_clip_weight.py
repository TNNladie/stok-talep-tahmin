"""Faz 2: hedef kırpma ve örnek ağırlıklandırma (en iyi kayıplar: tweedie1.9, regression_l1, log1p+L2)."""
from common import base_params, load_daily, make_weight, run

daily = load_daily()
bp = {k: v for k, v in base_params().items() if k != "tweedie_variance_power"}
TW = dict(bp, objective="tweedie", tweedie_variance_power=1.9)
L1 = dict(bp, objective="regression_l1")
LG = dict(bp, objective="regression")

# --- kırpma ---
for c in (None, 0.95, 0.98, 0.995, ("mad", 5)):
    run(f"tweedie1.9 clip={c}", TW, clip=c, daily=daily)
run("regression_l1 clip=None", L1, clip=None, daily=daily)
for c in (None, 0.95):
    run(f"log1p+L2 clip={c}", LG, clip=c, transform="log1p", daily=daily)

# --- ağırlık ---
for hl in (90, 180, 365):
    run(f"tweedie1.9 hl={hl}", TW, weight=make_weight(half_life=hl), daily=daily)
run("tweedie1.9 closed_w=0", TW, weight=make_weight(closed_w=0.0), daily=daily)
run("tweedie1.9 drop_closed", TW, drop_closed=True, daily=daily)
for hl in (180, 365):
    run(f"regression_l1 hl={hl}", L1, weight=make_weight(half_life=hl), daily=daily)
run("regression_l1 drop_closed", L1, drop_closed=True, daily=daily)
