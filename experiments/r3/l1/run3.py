import sys, itertools
sys.path.insert(0,'/home/claude/stok-talep-tahmin')
from experiments.r3.harness_v2 import *
from experiments.r3.l1 import model as M
import pandas as pd
daily=load_daily()
def row(kw):
    r=evaluate_v2(daily, lambda d,c,h: M.predict(d,c,h,**kw), "dev", "x")
    return dict(**{k:v for k,v in kw.items()},Bias=r['Bias'],W28=r['WAPE_28g'],WK=r['WEEK_STORE_WAPE'],MAE=r['MAE'],qB=r['q4']['Bias'],sB=r['summer']['Bias'],qW=r['q4']['WAPE_28g'],sW=r['summer']['WAPE_28g'],qK=r['q4']['WEEK_STORE_WAPE'],sK=r['summer']['WEEK_STORE_WAPE'])
if __name__=="__main__":
    rows=[]
    for thr,bmix,bm,bsw in itertools.product([100,200,500],[0,0.5,1.0],[1.0,1.2],[10000,365]):
        rows.append(row(dict(big_thr=thr,bmix=bmix,bm=bm,bshare_win=bsw)))
    d=pd.DataFrame(rows).round(3)
    pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
    print(d.sort_values('W28').head(25).to_string())
