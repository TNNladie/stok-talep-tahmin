from experiments.r3.holiday.holdout import *
from experiments.r3.harness_v2 import _fold_metrics
cut = pd.Timestamp('2010-12-09'); m, sd, bd = C['2010-12-09']
fut = daily[(daily.date>cut)&(daily.date<=cut+pd.Timedelta(days=H))][['item_id','date','qty']]
def ev(out):
    mm = fut.merge(out[['item_id','date','pred']], on=['item_id','date']); r=_fold_metrics(mm, cut)
    return {k:round(v,3) for k,v in r.items() if k in('MAE','Bias','WAPE_28g','WEEK_STORE_WAPE')} | {'S':round(r['_sp'])}
for hw in (1,3,5,7):
    for lo in (0.1,0.2,0.3):
        out,_,_=apply(m,sd,bd,cut,dict(HC,half_width=hw,lo=lo),('base','bulk')); print('hw',hw,'lo',lo,ev(out))
# 2011 cut
m2,sd2,bd2=C['2011-12-09']; c2=pd.Timestamp('2011-12-09')
print('plain 2011', round((m2.base+1.25*m2.bulk).sum()), 'base',round(m2.base.sum()),'bulk',round(m2.bulk.sum()))
for hw in (3,5):
    out,fb,fu=apply(m2,sd2,bd2,c2,dict(HC,half_width=hw),('base','bulk')); print('2011 hw',hw,round(out.pred.sum()), round((out.base*out.fb).sum()), round((out.bulk*out.fu).sum()))
out,fb,fu=apply(m2,sd2,bd2,c2,HC,('base','bulk'))
print(pd.DataFrame({'fb':fb,'fu':fu}).round(2).T.to_string())
