import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from experiments.r3.harness_v2 import load_daily, evaluate_v2, show_v2
from experiments.r3.hybrid import model
r = evaluate_v2(load_daily(), model.predict, "dev", "hybrid_selected"); print(show_v2(r))
r["_preds"].drop(columns="cut").to_parquet(Path(__file__).parent / "dev_preds.parquet")
