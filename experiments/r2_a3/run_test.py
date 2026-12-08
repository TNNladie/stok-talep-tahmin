import sys, json
sys.path.insert(0, "/home/claude/stok-talep-tahmin")
from experiments.harness import load_daily, evaluate, show
from experiments.r2_a3 import model as M
daily = load_daily()
out = {}
for name, fn in (("SECILEN_N150_w5_blend", M.predict), ("SECILEN_N150_w5_lgbm", M.predict_lgbm_only)):
    r = evaluate(daily, fn, "test", name); print(show(r), flush=True)
    out[name] = {k: r[k] for k in ("MAE", "WAPE", "Bias", "WAPE_28g", "fold_MAE", "sec")}
    if name.endswith("blend"):
        r["_preds"][["item_id", "date", "qty", "pred", "fold"]].to_parquet(
            "/home/claude/stok-talep-tahmin/experiments/r2_a3/test_preds.parquet")
# Referans (seçim değil): aynı tarif, yalnızca 50 ürün, tek tohum
for name, kind in (("REF_N50_blend", "pred_blend"), ("REF_N50_lgbm", "pred_lgbm")):
    fn = lambda df, cut, h, kind=kind: (lambda o: o[["item_id", "date"]].assign(pred=o[kind].values))(
        M.fit_predict(df, cut, h, N=50))
    r = evaluate(daily, fn, "test", name); print(show(r), flush=True)
    out[name] = {k: r[k] for k in ("MAE", "WAPE", "Bias", "WAPE_28g", "fold_MAE", "sec")}
json.dump(out, open("/home/claude/stok-talep-tahmin/experiments/r2_a3/test_results.json", "w"), indent=1)
