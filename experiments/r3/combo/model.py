"""R3-combo: seçilen birleşim = L2 tek başına (w1=0, w2=1, w3=0), lambda=1.25.

Dev'de L1/L3 ile harman L2'ye göre <0.5 puan WAPE_28g kazandırdı (en iyi fizibil 0.1*L3 + 0.9*L2: 37.93 vs 38.38) ve LOFO'da
kötüleştirdi; bu yüzden en basit çözüm (L2) seçildi. WEIGHTS değiştirilirse harman otomatik uygulanır.
predict(df, cut, horizon) -> DataFrame[item_id, date, pred]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.r3.l2 import model as L2  # noqa: E402

WEIGHTS = {"l1": 0.0, "l2": 1.0, "l3": 0.0}
LAM = 1.25


def predict(df, cut, horizon):
    out = None
    for k, w in WEIGHTS.items():
        if w == 0:
            continue
        if k == "l1":
            from experiments.r3.l1 import model as m
            p = m.predict(df, cut, horizon)
        elif k == "l2":
            p = L2.predict(df, cut, horizon, lam=LAM)
        else:
            from experiments.r3.l3 import model as m
            p = m.predict(df, cut, horizon)
        p = p[["item_id", "date", "pred"]].assign(pred=lambda x: x["pred"] * w)
        out = p if out is None else out.merge(p, on=["item_id", "date"], suffixes=("", "_b")).assign(pred=lambda x: x["pred"] + x["pred_b"])[["item_id", "date", "pred"]]
    return out
