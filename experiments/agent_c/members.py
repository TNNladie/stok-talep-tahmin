"""Ajan C — harman üyelerinin tahminlerini üretir ve önbelleğe alır.

Her üye için harness.evaluate ile birebir aynı kat düzeneği kullanılır (aynı hist/fut ayrımı,
gelecek qty gizli). Öznitelikler kat başına BİR kez hesaplanır, tüm üyeler bunu paylaşır.
Çıktı: experiments/agent_c/cache/{split}_{uye}.parquet  [item_id, date, qty, pred, fold]

Kullanım: python experiments/agent_c/members.py val [uye1 uye2 ...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.harness import CFG, H, N_JOBS, cutoffs, load_daily, make_feat  # noqa: E402
from src.evaluation.backtest import clip_target, train_matrix  # noqa: E402
from src.features.build import feature_columns  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)
CLIP_Q = CFG["forecast"].get("target_clip_quantile")


def lgbm(seed=42, **over):
    p = dict(CFG["models"]["lightgbm"])
    p.setdefault("objective", "tweedie")
    p.update(over)
    if p["objective"] != "tweedie":
        p.pop("tweedie_variance_power", None)
    p["n_jobs"] = N_JOBS
    return LGBMRegressor(random_state=seed, **p)


def xgb(seed=42):
    p = dict(CFG["models"]["xgboost"])
    p.setdefault("objective", "reg:tweedie")
    p["n_jobs"] = N_JOBS
    return XGBRegressor(random_state=seed, **p)


# Ağaç üyeleri: ad -> model kurucu. lgbm_s42 = projedeki mevcut final LightGBM (referans).
TREE_MEMBERS = {
    "lgbm_s42": lambda: lgbm(42),
    "lgbm_s1": lambda: lgbm(1),
    "lgbm_s2": lambda: lgbm(2),
    "lgbm_s3": lambda: lgbm(3),
    "lgbm_s4": lambda: lgbm(4),
    "xgb": lambda: xgb(42),
    "lgbm_q50": lambda: lgbm(42, objective="quantile", alpha=0.5),
    "lgbm_l1": lambda: lgbm(42, objective="regression_l1"),
}


def ma_pred(hist, fut, kind):
    """Basit baseline'lar. ma28 = harness.ma28_predict ile aynı (kapalı günleri yok sayar).
    ma28_open = son 28 AÇIK günün ortalaması x is_open. med28_open = aynı, medyan."""
    h = hist.sort_values("date")
    if kind == "ma28":
        lvl = h.groupby("item_id")["qty"].apply(lambda s: s.tail(28).mean())
        mult = 1.0
    else:
        ho = h[h["is_open"] == 1]
        agg = "mean" if kind == "ma28_open" else "median"
        lvl = ho.groupby("item_id")["qty"].apply(lambda s: getattr(s.tail(28), agg)())
        mult = fut["is_open"].to_numpy()
    return fut["item_id"].map(lvl).to_numpy() * mult


BASE_MEMBERS = ["ma28", "ma28_open", "med28_open"]
ALL = list(TREE_MEMBERS) + BASE_MEMBERS


def run(split: str, members: list[str]):
    daily = load_daily()
    out = {m: [] for m in members}
    for i, cut in enumerate(cutoffs(daily, split)):
        hist = daily[daily["date"] <= cut].copy()
        fut = daily[(daily["date"] > cut) & (daily["date"] <= cut + pd.Timedelta(days=H))]
        fut_in = fut.drop(columns=["qty"]).assign(qty=np.nan, price=np.nan)
        df = pd.concat([hist, fut_in], ignore_index=True)
        need_tree = [m for m in members if m in TREE_MEMBERS]
        if need_tree:
            feat = make_feat(df)
            cols = feature_columns(feat)
            train = train_matrix(feat, cut)
            test = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=H))]
            y = clip_target(train, CLIP_Q)
            Xtr, Xte = train[cols].fillna(0), test[cols].fillna(0)
            keys = test[["item_id", "date"]].reset_index(drop=True)
        for m in members:
            t0 = time.time()
            if m in TREE_MEMBERS:
                mdl = TREE_MEMBERS[m]()
                mdl.fit(Xtr, y)
                p = np.clip(mdl.predict(Xte), 0, None) * test["is_open"].to_numpy()
                pr = keys.assign(pred=p)
            else:
                pr = fut[["item_id", "date"]].reset_index(drop=True).assign(pred=ma_pred(hist, fut, m))
            mm = fut[["item_id", "date", "qty"]].merge(pr, on=["item_id", "date"], how="left")
            assert mm["pred"].notna().all(), m
            mm["fold"] = i
            out[m].append(mm)
            print(f"  {split} kat{i} {cut.date()} {m:<12} MAE={np.abs(mm.qty - mm.pred).mean():.3f} ({time.time()-t0:.0f}s)",
                  flush=True)
    for m, parts in out.items():
        pd.concat(parts, ignore_index=True).to_parquet(CACHE / f"{split}_{m}.parquet", index=False)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    members = sys.argv[2:] or ALL
    run(split, members)
