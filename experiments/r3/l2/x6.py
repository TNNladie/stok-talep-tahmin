import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
daily=load_daily()
reg=dict(num_leaves=15,min_child_samples=100,n_estimators=300,learning_rate=0.03,colsample_bytree=0.5,reg_lambda=10.0)
B=dict(lgb=reg,bulk_w=91,bulk_s=0.3,lam=1.0)
cfgs={"reg 3seeds":dict(B,seeds=(42,1,2)),
      "reg ma0.25":dict(B,ma_beta=0.25),"reg ma0.5":dict(B,ma_beta=0.5),"reg ma0.5 w28":dict(B,ma_beta=0.5,ma_w=28),
      "reg ma1.0 (saf ma91)":dict(B,ma_beta=1.0),
      "reg 3seeds ma0.3":dict(B,seeds=(42,1,2),ma_beta=0.3)}
for n,kw in cfgs.items():
    r=run(daily,n,**kw); print(line(r), np.round(r['fold_Bias'],2),flush=True); log(r,kw)
