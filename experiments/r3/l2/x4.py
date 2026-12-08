import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
daily=load_daily()
reg=dict(num_leaves=15,min_child_samples=100,n_estimators=300,learning_rate=0.03,colsample_bytree=0.5,reg_lambda=10.0)
bases={
 "reg":dict(lgb=reg),
 "reg7":dict(lgb={**reg,"num_leaves":7}),
 "reg600":dict(lgb={**reg,"n_estimators":600}),
 "reg_p95":dict(lgb=reg,thr="p95"),
 "reg_basic":dict(lgb=reg,feats="basic"),
 "reg_tw1.2":dict(lgb=reg,objective="tweedie",tw_power=1.2),
 "reg_hl90":dict(lgb=reg,half_life=90),
}
for bn,bk in bases.items():
    for W in (91,182,365):
        kw=dict(bk,bulk_w=W,bulk_s=0.3,lam=1.0)
        r=run(daily,f"{bn} W{W} lam1",**kw); print(line(r),flush=True); log(r,kw)
