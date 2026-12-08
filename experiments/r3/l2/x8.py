import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
daily=load_daily()
reg=dict(num_leaves=15,min_child_samples=100,n_estimators=300,learning_rate=0.03,colsample_bytree=0.5,reg_lambda=10.0)
B=dict(lgb=reg,ma_beta=0.5,ma_w=28)
cfgs={}
for W in (28,45,60):
    for s in (0.3,0.5): cfgs[f"bulk W{W} s{s}"]=dict(B,bulk_w=W,bulk_s=s)
for k,a in ((1,0.5),(2,0.5),(3,0.5),(3,1.0)): cfgs[f"W60 s0.3 calib k{k} a{a}"]=dict(B,bulk_w=60,bulk_s=0.3,calib_k=k,calib_a=a)
cfgs["W60 s0.3 lam1.1"]=dict(B,bulk_w=60,bulk_s=0.3,lam=1.1)
cfgs["W60 s0.3 lam1.2"]=dict(B,bulk_w=60,bulk_s=0.3,lam=1.2)
for n,kw in cfgs.items():
    r=run(daily,n,**kw); print(line(r), np.round(r['fold_Bias'],2),flush=True); log(r,kw)
