import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.bt import *
reg=dict(num_leaves=15,min_child_samples=100,n_estimators=300,learning_rate=0.03,colsample_bytree=0.5,reg_lambda=10.0)
core=["is_open","lag_28","roll_mean_7","roll_mean_28","roll_mean_91","ewm_28","ewm_91","nz_rate_28","store_rel","store_roll_28","dow","weekofyear","is_holiday","item_code",
      "st_l28","st_l91","st_sea14","st_sea28","st_yoy","st_exp","item_share91","item_share28","item_exp"]
cfgs={"R1 reg all":dict(lgb=reg),
      "R2 reg core":dict(lgb=reg,only=core),
      "R3 reg core -item_code":dict(lgb=reg,only=core,drop=("item_code",)),
      "R4 reg basic(no st)":dict(lgb=reg,feats="basic")}
for n,kw in cfgs.items(): basescore(n,**kw)
