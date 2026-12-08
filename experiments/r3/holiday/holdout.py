"""Noel dışarıda-tutulmuş sınama: kesim 2010-12-09 (ve makullük için 2011-12-09)."""
import sys, copy, pickle, os
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.models import stock as S
from src.features.build import make_future_frame
from src.data.clean import ensure_is_open
from experiments.r3.harness_v2 import _fold_metrics
cfg = load_config(); H = 28
daily = pd.read_parquet(ROOT/'data/processed/daily.parquet'); daily['item_id']=daily['item_id'].astype(str)
lines = pd.read_parquet(ROOT/'data/processed/lines.parquet'); lines['item_id']=lines['item_id'].astype(str)
CACHE = Path(__file__).parent/'comp.pkl'
def comps(cut):
    cut = pd.Timestamp(cut)
    if cut <= pd.Timestamp('2011-12-08'):
        hist = daily[daily.date<=cut]; fut = daily[(daily.date>cut)&(daily.date<=cut+pd.Timedelta(days=H))]
        df = pd.concat([hist, fut.assign(qty=np.nan, price=np.nan)], ignore_index=True)
    else:
        df = make_future_frame(ensure_is_open(daily), H)[['item_id','date','qty','price','is_open']]
    b = S.predict_base(df, lines, cut, H, cfg).rename(columns={'pred':'base'})
    u = S.predict_bulk(df, lines, cut, H, cfg).rename(columns={'pred':'bulk'})
    m = b.merge(u, on=['item_id','date'])
    d, x, bulk = S._prepare(df, lines, cut, H, cfg['stock']['bulk_threshold'])
    sd = x[x.date<=cut].groupby('date').agg(qty=('qty','sum'), is_open=('is_open','max')).reset_index()  # BAZ günlük
    bd = bulk.groupby(level=1).sum().reindex(sd['date']).fillna(0).rename('qty').reset_index(); 
    return m, sd, bd
if CACHE.exists(): C = pickle.load(open(CACHE,'rb'))
else:
    C = {c: comps(c) for c in ['2010-12-09','2011-12-09']}; pickle.dump(C, open(CACHE,'wb'))
def apply(m, sd, bd, cut, hc, which):
    c2 = copy.deepcopy(cfg); c2['stock']['holiday'] = hc
    dates = sorted(m.date.unique())
    fb = S.holiday_factors(sd, cut, dates, c2, 28)
    bdd = bd.merge(sd[['date','is_open']], on='date')
    fu = S.holiday_factors(bdd, cut, dates, c2, 60)
    out = m.copy()
    out['fb'] = out.date.map(fb) if 'base' in which else 1.0
    out['fu'] = out.date.map(fu) if 'bulk' in which else 1.0
    out['pred'] = out.base*out.fb + cfg['stock']['lam']*out.bulk*out.fu
    return out, fb, fu
HC = dict(start='12-01', end='01-15', half_width=3, max_years=3, min_ref_open=7, shrink=1.0, lo=0.2, hi=1.5)
if __name__=='__main__':
    cut = pd.Timestamp('2010-12-09'); m, sd, bd = C['2010-12-09']
    fut = daily[(daily.date>cut)&(daily.date<=cut+pd.Timedelta(days=H))][['item_id','date','qty']]
    def ev(out):
        mm = fut.merge(out[['item_id','date','pred']], on=['item_id','date']); r=_fold_metrics(mm, cut)
        return {k:round(v,3) for k,v in r.items() if not k.startswith('_')} | {'sum_pred':round(r['_sp']),'sum_y':round(r['_sy'])}
    m0 = m.assign(pred=m.base+cfg['stock']['lam']*m.bulk); print('plain', ev(m0))
    for which in (('base',),('bulk',),('base','bulk')):
        for sh in (1.0,0.75,0.5):
            out,fb,fu = apply(m,sd,bd,cut,dict(HC,shrink=sh),which); print(which, sh, ev(out))
    out,fb,fu = apply(m,sd,bd,cut,HC,('base','bulk'))
    print(pd.DataFrame({'fb':fb,'fu':fu}).round(3).T.to_string())
