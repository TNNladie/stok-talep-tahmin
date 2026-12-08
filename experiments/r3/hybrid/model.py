"""R3-hybrid: seviye (mağaza toplamı) L2'den, ürün dağılımı isteğe bağlı ensemble_total payından.

Dev'de hiçbir hibrit L2 saf'ı >=0.5 puan geçemedi -> SECILEN = L2 saf (alpha=0). alpha>0 (H2: pay karışımı, L2 günlük şekli) destekli.
predict(df, cut, horizon) -> DataFrame[item_id, date, pred]
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.r3.l2 import model as L2  # noqa: E402

LAM = 1.25
ALPHA = 0.0   # ensemble_total ürün payı ağırlığı (0 = L2 saf; SEÇİLEN)


def predict(df, cut, horizon, alpha: float = ALPHA, lam: float = LAM):
    p = L2.predict(df, cut, horizon, lam=lam)[["item_id", "date", "pred"]].copy()
    if alpha <= 0:
        return p
    from experiments.r3.harness_v2 import ref_total
    et = ref_total(df, cut, horizon)
    tl = p.groupby("item_id")["pred"].sum(); te = et.groupby("item_id")["pred"].sum().reindex(tl.index)
    T = tl.sum() * (alpha * te / te.sum() + (1 - alpha) * tl / tl.sum())
    s = p["pred"].clip(lower=0); tot = s.groupby(p["item_id"]).transform("sum"); n = s.groupby(p["item_id"]).transform("size")
    shp = np.where(tot > 0, s / tot.where(tot > 0, 1), 1.0 / n)
    p["pred"] = shp * p["item_id"].map(T).to_numpy()
    return p
