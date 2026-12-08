"""Faz 1: kayıp fonksiyonu karşılaştırması (ayarlı parametreler, clip 0.99 sabit)."""
from common import base_params, load_daily, run

daily = load_daily()
bp = base_params()


def P(**kw):
    p = {k: v for k, v in bp.items() if k != "tweedie_variance_power"}
    p.update(kw)
    return p


run("tweedie1.7 (referans)", P(objective="tweedie", tweedie_variance_power=1.7), daily=daily)
for vp in (1.1, 1.3, 1.5, 1.9):
    run(f"tweedie{vp}", P(objective="tweedie", tweedie_variance_power=vp), daily=daily)
run("poisson", P(objective="poisson"), daily=daily)
run("regression_l1", P(objective="regression_l1"), daily=daily)
run("quantile0.5", P(objective="quantile", alpha=0.5), daily=daily)
run("regression_l2", P(objective="regression"), daily=daily)
for a in (5.0, 20.0, 80.0):
    run(f"huber_a{a:g}", P(objective="huber", alpha=a), daily=daily)
run("log1p+L2", P(objective="regression"), transform="log1p", daily=daily)
run("log1p+L2+smear", P(objective="regression"), transform="log1p", smear=True, daily=daily)
