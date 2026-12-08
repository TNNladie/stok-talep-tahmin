import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
daily=load_daily()
reg=dict(num_leaves=15,min_child_samples=100,n_estimators=600,learning_rate=0.03,colsample_bytree=0.5,reg_lambda=10.0)
B=dict(lgb=reg,half_life=90,ma_beta=0.5,ma_w=28,bulk_w=60,bulk_s=0.3,lam=1.1)
cfgs={"n600 hl90 1seed":B,
 "n600 hl90 3seeds":dict(B,seeds=(42,1,2)),
 "n600 hl90 3seeds lam1.0":dict(B,seeds=(42,1,2),lam=1.0),
 "n600 hl90 3seeds lam1.2":dict(B,seeds=(42,1,2),lam=1.2),
 "n600 hl90 bulk=LGBM lam1.0":dict(B,bulk_mode="lgbm",lam=1.0),
 "n600 hl90 bulk=LGBM lam0.5":dict(B,bulk_mode="lgbm",lam=0.5),
}
for n,kw in cfgs.items():
    r=run(daily,n,**kw); print(line(r), np.round(r['fold_Bias'],2),flush=True); log(r,kw)
