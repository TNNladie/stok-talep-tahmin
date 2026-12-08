import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.bt import *
reg=dict(num_leaves=15,min_child_samples=100,n_estimators=300,learning_rate=0.03,colsample_bytree=0.5,reg_lambda=10.0)
cfgs={
 "S1 leaves7 mc200 n200":dict(lgb={**reg,"num_leaves":7,"min_child_samples":200,"n_estimators":200}),
 "S2 leaves7 mc100 n300 lr.03":dict(lgb={**reg,"num_leaves":7}),
 "S3 leaves31 mc100":dict(lgb={**reg,"num_leaves":31}),
 "S4 reg n150":dict(lgb={**reg,"n_estimators":150}),
 "S5 reg n600":dict(lgb={**reg,"n_estimators":600}),
 "S6 reg hl365":dict(lgb=reg,half_life=365),
 "S7 reg hl None":dict(lgb=reg,half_life=None),
 "S8 reg tweedie1.2":dict(lgb=reg,objective="tweedie",tw_power=1.2),
 "S9 reg tweedie1.1":dict(lgb=reg,objective="tweedie",tw_power=1.1),
 "S10 reg p95":dict(lgb=reg,thr="p95"),
 "S11 reg hl90":dict(lgb=reg,half_life=90),
}
for n,kw in cfgs.items(): basescore(n,**kw)
