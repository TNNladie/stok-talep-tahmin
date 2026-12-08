import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from experiments.r3.harness_v2 import _fold_metrics, _agg, CUTS
R3 = ROOT / "experiments" / "r3"
CUT = [pd.Timestamp(c) for c in CUTS["dev"]]
GR = {"q4": [0, 1, 2], "summer": [3, 4, 5]}

def load():
    D = {k: pd.read_parquet(R3 / k / "dev_preds.parquet").sort_values(["fold", "item_id", "date"]).reset_index(drop=True) for k in ("l1", "l2", "l3")}
    a = D["l1"]
    for k in ("l2", "l3"):
        assert (D[k][["item_id", "date", "fold"]].values == a[["item_id", "date", "fold"]].values).all()
        assert np.allclose(D[k]["qty"], a["qty"])
    return a[["item_id", "date", "qty", "fold"]].copy(), {k: D[k]["pred"].to_numpy() for k in D}

def fold_rows(base, pred):
    rows = []
    for i, c in enumerate(CUT):
        m = base[base.fold == i][["item_id", "date", "qty"]].assign(pred=pred[(base.fold == i).to_numpy()])
        rows.append(_fold_metrics(m, c))
    return rows

def summ(rows):
    out = _agg(rows)
    out["q4"] = _agg([rows[i] for i in GR["q4"]]); out["summer"] = _agg([rows[i] for i in GR["summer"]])
    return out

def feasible(s):
    return all(0.90 <= s[g]["Bias"] <= 1.10 and s[g]["WEEK_STORE_WAPE"] <= 22 for g in ("q4", "summer"))

def shape_combine(base, lvl_pred, shape_pred):
    """ürün x kat 28g toplamı lvl_pred'ten, günlük şekil shape_pred'ten."""
    d = base[["item_id", "fold"]].assign(l=lvl_pred, s=shape_pred)
    tl = d.groupby(["fold", "item_id"])["l"].transform("sum"); ts = d.groupby(["fold", "item_id"])["s"].transform("sum")
    n = d.groupby(["fold", "item_id"])["l"].transform("size")
    return np.where(ts > 0, d["s"] / ts.where(ts > 0, 1) * tl, tl / n)
