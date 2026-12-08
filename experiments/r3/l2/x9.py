import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
daily=load_daily()
reg=dict(num_leaves=15,min_child_samples=100,n_estimators=300,learning_rate=0.03,colsample_bytree=0.5,reg_lambda=10.0)
B=dict(lgb=reg,ma_beta=0.5,ma_w=28,bulk_w=60,bulk_s=0.3,lam=1.1)
cfgs={"ref (reg, ma.5/28, W60, lam1.1)":B,
 "basic feats (no store-season)":dict(B,feats="basic"),
 "p95 thr":dict(B,thr="p95"),
 "p95 thr lam1.0":dict(B,thr="p95",lam=1.0),
 "hl90":dict(B,half_life=90),
 "hl365":dict(B,half_life=365),
 "n600":dict(B,lgb={**reg,"n_estimators":600}),
 "tweedie1.2":dict(B,objective="tweedie",tw_power=1.2),
 "tweedie1.1":dict(B,objective="tweedie",tw_power=1.1),
 "leaves31":dict(B,lgb={**reg,"num_leaves":31}),
 "clip0.999":dict(B,clip_q=0.999),
}
for n,kw in cfgs.items():
    r=run(daily,n,**kw); print(line(r), np.round(r['fold_Bias'],2),flush=True); log(r,kw)
