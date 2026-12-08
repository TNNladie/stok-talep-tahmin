import sys
sys.path.insert(0,'/home/claude/stok-talep-tahmin')
from experiments.r3.harness_v2 import *
from experiments.r3.harness_v2 import goal_check
from experiments.r3.l1 import model as M
import pandas as pd, numpy as np
daily=load_daily()
variants={"L1_secilen":{}, "L1_itemsezon_kapali":dict(item_season=False), "L1_gamma0_sezonsuz":dict(gamma=0.0,item_season=False),
          "L1_bm1.2":dict(bm=1.2), "L1_win56":dict(win=56), "L1_thr200_bmix1":dict(big_thr=200,bmix=1.0)}
out=[]
for n,kw in variants.items():
    r=evaluate_v2(daily, lambda d,c,h: M.predict(d,c,h,**kw), "dev", n)
    print(show_v2(r))
    for g in (None,'q4','summer'): print('   goal',g,show_goal(r,g))
    out.append(flat_row(r))
    if n=="L1_secilen":
        P=r['_preds'][['item_id','date','qty','pred','fold']]; P.to_parquet('experiments/r3/l1/dev_preds.parquet',index=False)
pd.DataFrame(out).to_csv('experiments/r3/l1/dev_results.csv',index=False)
# sızıntı testi: kesim sonrası kalemleri 10x yap ve daily kesim sonrası qty'yi rastgele değiştir -> tahmin değişmemeli
cut=pd.Timestamp('2011-07-22')
full=daily.copy()
hist=full[full.date<=cut]; fut=full[(full.date>cut)&(full.date<=cut+pd.Timedelta(days=28))]
df1=pd.concat([hist,fut.assign(qty=np.nan,price=np.nan)],ignore_index=True)
p1=M.predict(df1,cut,28)
L=M._lines().copy(); M._LINES=L.assign(qty=np.where(L.date>cut,L.qty*10,L.qty))
df2=pd.concat([hist,fut.assign(qty=999.0,price=9.0)],ignore_index=True)
p2=M.predict(df2,cut,28)
print('LEAK TEST max abs diff', float((p1.sort_values(['item_id','date']).pred.to_numpy()-p2.sort_values(['item_id','date']).pred.to_numpy()).__abs__().max()))
