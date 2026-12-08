"""Seçim KİLİTLENDİKTEN sonra (AB, w=0.4) test katları — bir kez. R/B satırları yalnızca ablation."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.integrate.select import members, fold_mae
from experiments.harness import load_daily, cutoffs, H
from src.evaluation.metrics import all_metrics
d = members("test", ["R", "B", "AB"])
d.to_parquet(HERE / "test_members.parquet")
rows = []
for name, col, w in [("SEÇİLEN: AB + med28 (w=0.4)", "AB", 0.4), ("AB tek", "AB", 0.0), ("B + med28 (w=0.5)", "B", 0.5),
                     ("B tek", "B", 0.0), ("R + med28 (w=0.6)", "R", 0.6), ("R bag5 tek", "R", 0.0), ("med28_open", "R", 1.0)]:
    pred = (1 - w) * d[col] + w * d["med28_open"]
    fm = fold_mae(d, col, w)
    mets = [all_metrics(g["qty"], pred[g.index]) for _, g in d.groupby("fold")]
    rows.append({"yontem": name, "MAE": np.mean([m["MAE"] for m in mets]), "WAPE": np.mean([m["WAPE"] for m in mets]),
                 "RMSE": np.mean([m["RMSE"] for m in mets]), "kat_MAE": [round(x, 2) for x in fm]})
r = pd.DataFrame(rows); r.to_csv(HERE / "test_results.csv", index=False); print(r.round(3).to_string())
