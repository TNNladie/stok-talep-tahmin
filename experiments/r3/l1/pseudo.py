"""Ek 'sözde' katlar (yalnız dev tarafı): 2011-03-11 … 2011-08-19 haftalık cuma kesimleri (hedef <= 2011-09-16).
Amaç: yıl-önü sezon oranı mekanizmasının (gamma, ürün sezonu) Q4 dışı güvenilirliğini ölçmek. Seçim 6 dev katına dayanır."""
import sys
sys.path.insert(0,'/home/claude/stok-talep-tahmin')
from experiments.r3.harness_v2 import *
from experiments.r3.harness_v2 import _fold_metrics, _agg
from experiments.r3.l1 import model as M
import pandas as pd, numpy as np
daily=load_daily()
PCUTS=[pd.Timestamp(x) for x in pd.date_range('2011-03-11','2011-08-19',freq='7D')]
assert all(c.dayofweek==4 for c in PCUTS) and PCUTS[-1]+pd.Timedelta(days=28)<=pd.Timestamp('2011-09-16')
def pseudo(**kw):
    rows=[]
    for cut in PCUTS:
        hist=daily[daily.date<=cut]; fut=daily[(daily.date>cut)&(daily.date<=cut+pd.Timedelta(days=28))]
        fi=fut.drop(columns=['qty']).assign(qty=np.nan,price=np.nan)
        p=M.predict(pd.concat([hist,fi],ignore_index=True),cut,28,**kw)
        m=fut[['item_id','date','qty']].merge(p,on=['item_id','date'])
        rows.append(_fold_metrics(m,cut))
    return _agg(rows)
if __name__=="__main__":
    for g in [0,0.5,1.0]:
        for item in [False,True]:
            r=pseudo(win=28,swin=28,gamma=g,item_season=item)
            print(g,item,{k:round(v,2) for k,v in r.items()})
