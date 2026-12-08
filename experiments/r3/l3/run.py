"""Keşif çalıştırıcı: python experiments/r3/l3/run.py ad1 ad2 ...  (yalnız dev)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from experiments.r3.harness_v2 import load_daily, evaluate_v2, show_v2, show_goal, flat_row
from experiments.r3.l3 import lib

OUT = Path(__file__).resolve().parent / "out"
CFGS = {
 "S0_item":      dict(store=False),
 "S0_store":     dict(),
 "S0_tw12":      dict(objective="tweedie", tw=1.2),
 "S0_tw12_clip": dict(objective="tweedie", tw=1.2, clip=0.999),
 "S0_rf":        dict(model="rf"),
 "S0_real":      dict(pred="real"),
 "N150_w5":      dict(N=150, w50=5.0),
 "N150_w2":      dict(N=150, w50=2.0),
 "N300_w3":      dict(N=300, w50=3.0),
 "ST4":          dict(train_hh=(7, 14, 21, 28), pred="real"),
 "ST4_N150":     dict(train_hh=(7, 14, 21, 28), pred="real", N=150, w50=3.0),
 "S0_fclip":     dict(fclip=0.99),
 "ST4_fclip":    dict(train_hh=(7, 14, 21, 28), pred="real", fclip=0.99),
 "BOOT3_N150":   dict(boot=3, N=150, w50=5.0),
 "BOOT3_item":   dict(boot=3, store=False),
 "DAILY":        dict(objective="tweedie", tw=1.9, clip=0.99, blend=0.4),
 "BOOT3_item_N150": dict(boot=3, store=False, N=150, w50=5.0),
 "BOOT3":        dict(boot=3),
 "SEED3":        dict(boot=0, seeds3=True),
}

def make_fn(cfg, cal=None):
    def fn(df, cut, horizon):
        c = {k: v for k, v in cfg.items() if k not in ("seeds3", "blend")}
        if cfg.get("seeds3"):
            ps = [lib.cached_fit_predict(df, cut, horizon, {**c, "seed": s}) for s in (42, 43, 44)]
            out = ps[0].copy(); out["pred"] = np.mean([p["pred"].to_numpy() for p in ps], axis=0)
        else:
            out = lib.cached_fit_predict(df, cut, horizon, c).copy()
        if cfg.get("blend"):
            out["pred"] = (1 - cfg["blend"]) * out["pred"] + cfg["blend"] * out["med28"]
        if cal:
            f = lib.calib_factor(df, cut, horizon, c, **cal)
            out["pred"] = out["pred"] * f
        return out[["item_id", "date", "pred"]]
    return fn

if __name__ == "__main__":
    daily = load_daily()
    for name in sys.argv[1:]:
        cal = None
        base = name
        if "+cal" in name:
            base, _, k = name.partition("+cal"); cal = dict(k_back=int(k or 2))
        res = evaluate_v2(daily, make_fn(CFGS[base], cal), "dev", name)
        print(show_v2(res)); print("   GOAL all   :", show_goal(res)); print("   GOAL q4    :", show_goal(res, "q4")); print("   GOAL summer:", show_goal(res, "summer"), flush=True)
        row = flat_row(res); row["stage"] = "dev"
        with open(OUT / "results.jsonl", "a") as f: f.write(json.dumps(row, default=str) + "\n")
        res["_preds"].to_parquet(OUT / f"preds_{name}.parquet")
