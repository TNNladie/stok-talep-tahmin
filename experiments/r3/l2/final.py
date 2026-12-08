"""Seçilen varyantın dev değerlendirmesi: dev_preds.parquet, final_dev.json, bileşen/floor teşhisleri. test ÇALIŞTIRILMAZ."""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
from experiments.r3.harness_v2 import CUTS
daily = load_daily(); HERE = Path(__file__).parent
res = evaluate_v2(daily, M.predict, "dev", "L2 selected")
print(show_v2(res)); print("ALL   :", show_goal(res)); print("Q4    :", show_goal(res, "q4")); print("SUMMER:", show_goal(res, "summer"))
P = res["_preds"][["item_id", "date", "qty", "pred", "fold"]]
P.to_parquet(HERE / "dev_preds.parquet", index=False)
out = {"all": {k: res[k] for k in ("MAE","WAPE","Bias","Bias_pooled","WAPE_28g","WEEK_STORE_WAPE")}, "q4": res["q4"], "summer": res["summer"],
       "goal_all": goal_check(res), "goal_q4": goal_check(res, "q4"), "goal_summer": goal_check(res, "summer"),
       "fold_Bias": res["fold_Bias"], "fold_MAE": res["fold_MAE"], "fold_WAPE_28g": res["fold_WAPE_28g"], "fold_WEEK_STORE_WAPE": res["fold_WEEK_STORE_WAPE"]}
# bileşenler + floor teşhisi
def w28(a, p):
    t = pd.DataFrame({"a": a, "p": p}); return None
rows = []
for i, c in enumerate(CUTS["dev"]):
    cut = pd.Timestamp(c)
    full = pd.concat([daily[daily.date <= cut], daily[(daily.date > cut) & (daily.date <= cut + pd.Timedelta(days=28))].assign(qty=np.nan, price=np.nan)], ignore_index=True)
    cc = M.SELECTED
    b = M.predict_base(full, cut, 28).rename(columns={"pred": "pb"}); u = M.predict_bulk(full, cut, 28).rename(columns={"pred": "pu"})
    L = M.load_lines(); Lf = L[(L.date > cut) & (L.date <= cut + pd.Timedelta(days=28))]
    isb = Lf.qty >= 200
    tb = Lf.qty.where(~isb, 0).groupby([Lf.item_id, Lf.date]).sum().rename("tb"); tu = Lf.qty.where(isb, 0).groupby([Lf.item_id, Lf.date]).sum().rename("tu")
    m = b.merge(u, on=["item_id", "date"]).merge(tb.reset_index(), on=["item_id", "date"], how="left").merge(tu.reset_index(), on=["item_id", "date"], how="left").fillna(0)
    lam = cc["lam"]
    def metr(act, pred):
        t = m.assign(a=act, p=pred); tot = t.groupby("item_id")[["a", "p"]].sum()
        wk = t.assign(k=((t.date - cut).dt.days - 1) // 7).groupby("k")[["a", "p"]].sum()
        return dict(bias=t.p.sum() / t.a.sum(), w28=(tot.a - tot.p).abs().sum() / tot.a.sum() * 100, wk=(wk.a - wk.p).abs().sum() / wk.a.sum() * 100)
    act = m.tb + m.tu
    r = {"fold": i, "cut": c, "act_base": m.tb.sum(), "act_bulk": m.tu.sum(), "bulk_share": m.tu.sum() / act.sum()}
    for nm, (a, p) in {"base": (m.tb, m.pb), "bulk_exp": (m.tu, lam * m.pu), "total": (act, m.pb + lam * m.pu),
                       "floor_oracleBase+predBulk": (act, m.tb + lam * m.pu), "floor_predBase+oracleBulk": (act, m.pb + m.tu)}.items():
        mm = metr(a, p)
        for k, v in mm.items(): r[f"{nm}_{k}"] = v
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv(HERE / "component_diag.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(D.round(3).T)
summ = {}
for nm in ("base", "bulk_exp", "total", "floor_oracleBase+predBulk", "floor_predBase+oracleBulk"):
    summ[nm] = {g: {k: float(D[f"{nm}_{k}"].iloc[idx].mean()) for k in ("bias", "w28", "wk")} for g, idx in (("all", range(6)), ("q4", range(3)), ("summer", range(3, 6)))}
out["components"] = summ; out["bulk_share_folds"] = D.bulk_share.round(3).tolist()
json.dump(out, open(HERE / "final_dev.json", "w"), indent=1, default=float)
print(json.dumps(summ, indent=1))
