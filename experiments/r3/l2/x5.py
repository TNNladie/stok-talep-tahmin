import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
daily=load_daily()
reg=dict(num_leaves=15,min_child_samples=100,n_estimators=300,learning_rate=0.03,colsample_bytree=0.5,reg_lambda=10.0)
for bn,bk in {"reg":dict(lgb=reg),"reg_hl90":dict(lgb=reg,half_life=90)}.items():
  for k,a in ((0,1),(1,1.0),(2,1.0),(3,1.0),(2,0.5),(3,0.5)):
    kw=dict(bk,bulk_w=91,bulk_s=0.3,lam=1.0,calib_k=k,calib_a=a)
    r=run(daily,f"{bn} k{k} a{a}",**kw); print(line(r), np.round(r['fold_Bias'],2),flush=True); log(r,kw)
