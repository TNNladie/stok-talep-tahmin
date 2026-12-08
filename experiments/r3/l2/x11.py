import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
daily=load_daily()
for lam in (1.0,1.1,1.2,1.25,1.3):
    r=run(daily,f"SELECTED lam{lam}",**{**M.SELECTED,"lam":lam}); print(line(r), np.round(r['fold_Bias'],2),flush=True); log(r,{**M.SELECTED,"lam":lam})
