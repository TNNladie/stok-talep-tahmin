"""python final_eval.py val|test — SELECTED varyantı model.predict ile (5 tohum) değerlendirir. test: tek seferlik."""
import sys, json
sys.path.insert(0, "/home/claude/stok-talep-tahmin")
from experiments.harness import load_daily, evaluate, show
from experiments.r2_a2 import model as M
split = sys.argv[1]
r = evaluate(load_daily(), M.predict, split, "SECILEN base(eski)+0.5*bulk182 5 tohum")
p = r.pop("_preds"); print(show(r))
if split == "test": p.to_parquet(M.HERE / "test_preds.parquet")
json.dump(r, open(M.HERE / f"final_{split}.json", "w"), ensure_ascii=False)
