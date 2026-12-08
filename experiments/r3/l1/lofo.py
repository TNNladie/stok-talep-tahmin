import sys, itertools, pickle
sys.path.insert(0,'/home/claude/stok-talep-tahmin')
from experiments.r3.harness_v2 import *
from experiments.r3.l1 import model as M
import pandas as pd, numpy as np
daily=load_daily()
grid=list(itertools.product([200,500],[0.8,1.0,1.2,1.4],[28,56],[0.0,0.5,1.0],[0.5,1.0]))
recs=[]
for thr,bm,win,g,bmix in grid:
    kw=dict(big_thr=thr,bm=bm,win=win,gamma=g,bmix=bmix)
    r=evaluate_v2(daily, lambda d,c,h: M.predict(d,c,h,**kw), "dev", "x")
    # kat başına WAPE_28g
    P=r['_preds']; w28=[]
    for f,gp in P.groupby('fold'):
        t=gp.groupby('item_id')[['qty','pred']].sum(); w28.append((t.qty-t.pred).abs().sum()/t.qty.sum()*100)
    recs.append(dict(kw=kw,fb=r['fold_Bias'],fk=r['fold_WEEK_STORE_WAPE'],fw=w28,r=r))
def loss(rec,idx): 
    return np.mean([0.5*rec['fw'][i]+rec['fk'][i]+40*abs(rec['fb'][i]-1) for i in idx])
allf=list(range(6))
best=min(recs,key=lambda x:loss(x,allf)); print('full-fit best',best['kw'],round(loss(best,allf),2))
print('LOFO:')
tot=[];
for h in allf:
    tr=[i for i in allf if i!=h]; b=min(recs,key=lambda x:loss(x,tr))
    print(' hold',h,'chosen',b['kw'],'heldout loss',round(loss(b,[h]),2),'| fullfit-cfg heldout',round(loss(best,[h]),2))
    tot.append(loss(b,[h]))
print('LOFO mean loss',round(np.mean(tot),2),'full-fit in-sample',round(loss(best,allf),2))
top=sorted(recs,key=lambda x:loss(x,allf))[:12]
for t in top: print(round(loss(t,allf),2),t['kw'],'Bias',round(t['r']['Bias'],3),'q4B',round(t['r']['q4']['Bias'],3),'sB',round(t['r']['summer']['Bias'],3),'W28',round(t['r']['WAPE_28g'],1),'WK',round(t['r']['WEEK_STORE_WAPE'],1))
