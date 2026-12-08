import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.harness import load_daily, evaluate, show
from experiments.r2_a1 import model as M
d = load_daily()
rv = evaluate(d, M.predict, "val", "SECILEN B4 clip=None 3 tohum blend"); print(show(rv), flush=True)
rv.pop("_preds"); json.dump(rv, open(Path(__file__).parent / "final_val.json", "w"))
rt = evaluate(d, M.predict, "test", "SECILEN B4 clip=None 3 tohum blend"); print(show(rt), flush=True)
p = rt.pop("_preds"); p.to_parquet(Path(__file__).parent / "test_preds.parquet", index=False)
json.dump(rt, open(Path(__file__).parent / "final_test.json", "w"))
