import sys, copy
from experiments.r3.harness_v2 import _fold_metrics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from experiments.r3.holiday.holdout import *
from src.models.stock import predict_stock
cut = pd.Timestamp('2010-12-09')
hist = daily[daily.date<=cut]; fut = daily[(daily.date>cut)&(daily.date<=cut+pd.Timedelta(days=H))]
df = pd.concat([hist, fut.assign(qty=np.nan, price=np.nan)], ignore_index=True)
rows=[]
for en in (False, True):
    c = copy.deepcopy(cfg); c['stock']['holiday']['enabled']=en
    p = predict_stock(df, lines, cut, H, c)
    mm = fut[['item_id','date','qty']].merge(p, on=['item_id','date']); r=_fold_metrics(mm, cut)
    print('holiday' if en else 'plain', {k:round(v,3) for k,v in r.items()})
