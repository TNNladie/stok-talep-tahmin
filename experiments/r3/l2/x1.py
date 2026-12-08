import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
daily = load_daily()
t=time.time()
cfg = dict(thr="fixed200", objective="poisson", feats="store")
res = run(daily, "A poisson store fixed200 lam1", **cfg)
print(line(res), flush=True); log(res, cfg)
print(show_goal(res), "\n q4:", show_goal(res,"q4"), "\n su:", show_goal(res,"summer"))
print(res["fold_Bias"], time.time()-t)
