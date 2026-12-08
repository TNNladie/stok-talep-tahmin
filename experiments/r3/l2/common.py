import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from experiments.r3.harness_v2 import load_daily, evaluate_v2, show_v2, goal_check, show_goal, flat_row
from experiments.r3.l2 import model as M

def run(daily, name, **kw):
    fn = M.make_predict(**kw)
    res = evaluate_v2(daily, fn, "dev", name)
    return res

def line(res):
    q, s = res["q4"], res["summer"]
    return (f"{res['name']:<34} MAE={res['MAE']:.1f} Bias={res['Bias']:.3f} [q4 {q['Bias']:.3f} su {s['Bias']:.3f}] "
            f"W28={res['WAPE_28g']:.1f} [q4 {q['WAPE_28g']:.1f} su {s['WAPE_28g']:.1f}] "
            f"WK={res['WEEK_STORE_WAPE']:.1f} [q4 {q['WEEK_STORE_WAPE']:.1f} su {s['WEEK_STORE_WAPE']:.1f}] ({res['sec']}s)")

LOG = Path(__file__).parent / "explore_log.jsonl"
def log(res, cfg):
    with open(LOG, "a") as f:
        f.write(json.dumps({"name": res["name"], "cfg": {k: str(v) for k, v in cfg.items()},
                            **{k: round(res[k], 3) for k in ("MAE","Bias","WAPE_28g","WEEK_STORE_WAPE")},
                            **{f"{g}_{k}": round(res[g][k], 3) for g in ("q4","summer") for k in ("MAE","Bias","WAPE_28g","WEEK_STORE_WAPE")},
                            "goal": show_goal(res), "goal_q4": show_goal(res,"q4"), "goal_summer": show_goal(res,"summer")}) + "\n")
