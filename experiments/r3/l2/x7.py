import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
daily=load_daily()
reg=dict(num_leaves=15,min_child_samples=100,n_estimators=300,learning_rate=0.03,colsample_bytree=0.5,reg_lambda=10.0)
B=dict(lgb=reg,ma_beta=0.5,ma_w=28)
cfgs={}
for s in (0.0,0.3,0.6,1.0): cfgs[f"bulk s{s} W91"]=dict(B,bulk_w=91,bulk_s=s)
for W in (60,182): cfgs[f"bulk s0.3 W{W}"]=dict(B,bulk_w=W,bulk_s=0.3)
for g in (0.5,1.0): cfgs[f"bulk s0.3 W91 season{g}"]=dict(B,bulk_w=91,bulk_s=0.3,bulk_season=g)
for lam in (0.8,1.2,1.5): cfgs[f"bulk s0.3 W91 lam{lam}"]=dict(B,bulk_w=91,bulk_s=0.3,lam=lam)
for n,kw in cfgs.items():
    r=run(daily,n,**kw); print(line(r), np.round(r['fold_Bias'],2),flush=True); log(r,kw)
