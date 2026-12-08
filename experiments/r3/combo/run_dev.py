import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.harness_v2 import load_daily, evaluate_v2, show_v2, show_goal
from experiments.r3.combo import model as M
res = evaluate_v2(load_daily(), M.predict, "dev", "combo")
print(show_v2(res)); print("ALL   :", show_goal(res)); print("Q4    :", show_goal(res, "q4")); print("SUMMER:", show_goal(res, "summer"))
res["_preds"][["item_id", "date", "qty", "pred", "fold"]].to_parquet(Path(__file__).parent / "dev_preds.parquet", index=False)
