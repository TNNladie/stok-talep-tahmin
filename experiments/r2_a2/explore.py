"""Önbellekteki bileşenlerden varyant tablosu (yalnızca doğrulama). python explore.py [split]"""
import sys, json
sys.path.insert(0, "/home/claude/stok-talep-tahmin")
import pandas as pd, numpy as np
from experiments.harness import load_daily, evaluate, show
from experiments.r2_a2 import model as M
split = sys.argv[1] if len(sys.argv) > 1 else "val"
CD = M.HERE / "cache"
d = load_daily()
def C(n): return pd.read_parquet(CD / f"{split}_{n}.parquet")
def pf(frame_fn):
    """evaluate için: fold'u tarih aralığından bulmadan, kesime göre bileşeni süz."""
    def fn(df, cut, h):
        f = frame_fn()
        m = f[(f.date > cut) & (f.date <= cut + pd.Timedelta(days=h))]
        return m[["item_id", "date", "pred"]]
    return fn
def mk(lgn, mdn, bxn=None, lam=0.0, w=0.4):
    lg, md = C(lgn), C(mdn); bx = C(bxn) if bxn else None
    b = M.blend(lg, md, w)
    if bx is not None and lam: b = M.combine(b, bx[["item_id", "date", "bulk_exp"]], lam)
    return b
rows = []
def run(name, frame):
    r = evaluate(d, pf(lambda: frame), split, name); r.pop("_preds")
    rows.append(r); print(show(r) if False else f"{name:<42} MAE={r['MAE']:.3f} WAPE={r['WAPE']:.2f} Bias={r['Bias']:.3f} W28={r['WAPE_28g']:.2f} {r['fold_MAE']}", flush=True)
run("A ref: LGBM(qty,eski)+med(qty) 1 tohum", mk("lg_qty_old_s1", "md_qty"))
run("B: LGBM(qty,eski+yeni)+med(qty)", mk("lg_qty_new_s1", "md_qty"))
for lam in (0.25, 0.5, 0.75, 1):
    run(f"A+λ{lam}·bulk182", mk("lg_qty_old_s1", "md_qty", "bx_182", lam))
for bx in ("bx_91", "bx_182", "bx_365", "bx_avg"):
    for lam in (0.25, 0.5, 0.75, 1):
        run(f"D base(eski) λ={lam} {bx}", mk("lg_base_old_s1", "md_base", bx, lam))
if (CD / f"{split}_lg_base_new_s1.parquet").exists():
    for lam in (0, 0.5, 1):
        run(f"E base(+yeni) λ={lam} bx_182", mk("lg_base_new_s1", "md_base", "bx_182", lam))
pd.DataFrame(rows).drop(columns=["fold_MAE"]).to_csv(M.HERE / f"explore_{split}.csv", index=False)
