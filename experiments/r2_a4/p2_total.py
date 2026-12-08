"""Doğrudan toplam modeli: varyantlar için T̂ önbelleği + yalnızca toplam kalitesi (WAPE_28g, Bias)."""
import sys
from lib import *
from totalmodel import fit_total, predict_total_sum

split = sys.argv[1]
daily = load_daily()
VARS = {
    "tot_l2": dict(params={}),
    "tot_tw": dict(params=dict(objective="tweedie", tweedie_variance_power=1.3)),
    "tot_l2_hl365": dict(params={}, half_life=365),
    "tot_l2_deep": dict(params=dict(num_leaves=12, n_estimators=400, min_child_samples=25)),
}
rows = []
for cut in cutoffs(daily, split):
    df = mask_future(daily, cut)
    act = daily[(daily.date > cut) & (daily.date <= cut + pd.Timedelta(days=H))].groupby("item_id").qty.sum()
    ma = daily[daily.date <= cut].sort_values("date").groupby("item_id").qty.apply(lambda s: s.tail(28).mean()) * 28
    ma.name = "ma28sum"
    out = pd.DataFrame({"act": act, "ma28": ma})
    for v, kw in VARS.items():
        ms = fit_total(df, cut, **kw)
        out[v] = predict_total_sum(ms, df, cut)
    out["cut"] = cut
    out.index.name = "item_id"
    out.reset_index().to_parquet(CACHE / f"tot_{pd.Timestamp(cut).date()}.parquet")
    for c in [c for c in out.columns if c not in ("act", "cut")]:
        rows.append(dict(cut=cut.date(), v=c, wape=(out.act - out[c]).abs().sum() / out.act.sum() * 100, bias=out[c].sum() / out.act.sum()))
r = pd.DataFrame(rows)
print(r.pivot(index="v", columns="cut", values="wape").assign(mean=lambda x: x.mean(axis=1)).round(2))
print(r.pivot(index="v", columns="cut", values="bias").assign(mean=lambda x: x.mean(axis=1)).round(3))
