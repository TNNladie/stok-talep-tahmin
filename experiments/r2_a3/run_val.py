import sys, json, time
sys.path.insert(0, "/home/claude/stok-talep-tahmin")
from experiments.harness import load_daily, evaluate
from experiments.r2_a3 import model as M
daily = load_daily()
V = {
 "N50": dict(N=50), "N150": dict(N=150), "N300": dict(N=300), "N500": dict(N=500),
 "N150_scale": dict(N=150, scale=True), "N300_scale": dict(N=300, scale=True),
 "N150_cat": dict(N=150, cat=True), "N300_cat": dict(N=300, cat=True),
 "N150_w2": dict(N=150, w50=2.0), "N150_w5": dict(N=150, w50=5.0),
 "N300_w2": dict(N=300, w50=2.0), "N300_w5": dict(N=300, w50=5.0),
}
names = sys.argv[1:] or list(V)
for n in names:
    kw = V[n]; t = time.time()
    for kind, col in (("blend", "pred_blend"), ("lgbm", "pred_lgbm")):
        fn = lambda df, cut, h, kw=kw, col=col: (lambda o: o[["item_id","date"]].assign(pred=o[col].values))(M.fit_predict(df, cut, h, **kw))
        r = evaluate(daily, fn, "val", n)
        row = {k: r[k] for k in ("MAE","WAPE","Bias","WAPE_28g","fold_MAE")}
        row.update(variant=n, kind=kind, sec=round(time.time()-t,1))
        print(json.dumps(row), flush=True)
        open("/home/claude/stok-talep-tahmin/experiments/r2_a3/val_results.jsonl","a").write(json.dumps(row)+"\n")
