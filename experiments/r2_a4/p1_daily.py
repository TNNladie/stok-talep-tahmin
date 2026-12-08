"""Deney 1: ortalama hedefli günlük modeller (tek tohum) + final bag (5 tohum) önbelleği. split argümanı: val|test"""
import sys, json
from lib import *

split = sys.argv[1]
only = sys.argv[2:] or None
daily = load_daily()
CONFIGS = {
    "tw12_c99": dict(objective="tweedie", power=1.2, clip_q=0.99),
    "tw135_c99": dict(objective="tweedie", power=1.35, clip_q=0.99),
    "tw15_c99": dict(objective="tweedie", power=1.5, clip_q=0.99),
    "poi_c99": dict(objective="poisson", clip_q=0.99),
    "tw135_cNone": dict(objective="tweedie", power=1.35, clip_q=None),
    "tw135_c995": dict(objective="tweedie", power=1.35, clip_q=0.995),
    "poi_cNone": dict(objective="poisson", clip_q=None),
    "poi_c995": dict(objective="poisson", clip_q=0.995),
    "final_bag": dict(objective="tweedie", power=1.9, clip_q=0.99, seeds=(42, 1, 2, 3, 4)),
}
for name, kw in CONFIGS.items():
    if only and name not in only:
        continue
    for cut in cutoffs(daily, split):
        daily_pred(mask_future(daily, cut), cut, f"{name}", **kw)
        print(name, cut.date(), flush=True)
