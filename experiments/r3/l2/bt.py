"""Yalnız baz bileşen: kat başına baz Bias ve baz MAE (baz gerçeği = kalem bölünmesi; teşhis)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
from experiments.r3.harness_v2 import CUTS
import json
daily = load_daily()
def base_truth(cut, thr):
    L = M.load_lines(); Lf = L[(L.date>cut)&(L.date<=cut+pd.Timedelta(days=28))]
    isb = Lf.qty>=200 if thr=="fixed200" else Lf.qty>Lf.item_id.map(M.lines_upto(cut).groupby("item_id").qty.quantile(.95))
    return Lf.qty.where(~isb,0).groupby([Lf.item_id,Lf.date]).sum().rename("bq").reset_index()
def basescore(name, **kw):
    cf={**M.DEFAULT, **kw}; t=time.time(); rows=[]
    for c in CUTS["dev"]:
        cut=pd.Timestamp(c)
        full=pd.concat([daily[daily.date<=cut], daily[(daily.date>cut)&(daily.date<=cut+pd.Timedelta(days=28))].assign(qty=np.nan,price=np.nan)],ignore_index=True)
        p=M.base_raw(full,cut,28,cf); bt=base_truth(cut,cf["thr"])
        m=p.merge(bt,on=["item_id","date"],how="left").fillna({"bq":0})
        wk=m.groupby(((m.date-cut).dt.days-1)//7)[["bq","pred"]].sum()
        tot=m.groupby("item_id")[["bq","pred"]].sum()
        rows.append(dict(bias=m.pred.sum()/m.bq.sum(), mae=(m.bq-m.pred).abs().mean(),
                         w28=(tot.bq-tot.pred).abs().sum()/tot.bq.sum()*100, wk=(wk.bq-wk.pred).abs().sum()/wk.bq.sum()*100))
    r=pd.DataFrame(rows)
    print(f"{name:<40} bias q4 {r.bias[:3].mean():.3f} su {r.bias[3:].mean():.3f} | folds {np.round(r.bias.values,2)} | MAE {r.mae.mean():.2f} W28 {r.w28.mean():.1f} WK {r.wk.mean():.1f} ({time.time()-t:.0f}s)",flush=True)
    return r
if __name__=="__main__":
    for name,kw in json.loads(sys.argv[1]).items(): basescore(name, **kw)
