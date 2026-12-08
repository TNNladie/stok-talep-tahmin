"""ensemble_total (+ma28) dev tahminlerini önbelleğe alır."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from experiments.r3.harness_v2 import load_daily, evaluate_v2, ref_total, ref_ma28, show_v2
d = load_daily()
for n, f in [("ensemble_total", ref_total), ("ma28", ref_ma28)]:
    r = evaluate_v2(d, f, "dev", n); print(show_v2(r), flush=True)
    r["_preds"].to_parquet(Path(__file__).parent / "cache" / f"{n}_dev.parquet")
