import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
from experiments.r3.harness_v2 import CUTS
daily = load_daily()

def diag(cfgs, bulk_cfgs=None, cuts=CUTS["dev"]):
    """Kat başına: gerçek baz/toptan toplamı, baz tahmini toplamı, toptan beklentisi toplamı."""
    rows=[]
    for i,c in enumerate(cuts):
        cut=pd.Timestamp(c)
        hist = daily[daily.date<=cut]; fut = daily[(daily.date>cut)&(daily.date<=cut+pd.Timedelta(days=28))]
        full = pd.concat([hist, fut.assign(qty=np.nan, price=np.nan)], ignore_index=True)
        for name, kw in cfgs.items():
            cf = {**M.DEFAULT, **kw}
            # gerçek bölünme (değerlendirme amaçlı: kalemler kesim sonrası dahil, yalnızca teşhis)
            L = M.load_lines(); L = L[(L.date>cut)&(L.date<=cut+pd.Timedelta(days=28))]
            if cf["thr"]=="fixed200": isb = L.qty>=200
            else:
                t = M.lines_upto(cut).groupby("item_id").qty.quantile(.95); isb = L.qty > L.item_id.map(t)
            ab, au = L.qty[~isb].sum(), L.qty[isb].sum()
            b = M.base_raw(full, cut, 28, cf); bu = M.bulk_expect(full, cut, 28, cf)
            rows.append(dict(cfg=name, fold=i, act_base=ab, act_bulk=au, pred_base=b.pred.sum(), pred_bulk=bu.pred.sum(),
                             base_bias=b.pred.sum()/ab, bulk_ratio=bu.pred.sum()/au if au else np.nan))
    return pd.DataFrame(rows)
if __name__=="__main__":
    import json
    cfgs = json.loads(sys.argv[1])
    d = diag(cfgs)
    pd.set_option("display.width",200)
    print(d.round(3).to_string())
    print(d.groupby("cfg")[["base_bias","bulk_ratio"]].mean().round(3))
