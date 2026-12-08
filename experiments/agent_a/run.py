"""Ajan A deney koşucusu.

python experiments/agent_a/run.py --name X --groups ewm dist --drop dom [--split val] [--seeds 42]
Sonuçlar experiments/agent_a/results.jsonl dosyasına eklenir.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from experiments.harness import (baseline_predict, evaluate, fit_predict_lgbm, lgbm_params,  # noqa: E402
                                 load_daily, make_feat, show)
from src.features.build import feature_columns  # noqa: E402
from fe_lab import DROPS, add_groups  # noqa: E402


def make_predict(groups, drops, seed=None, final=False):
    def predict(df, cut, horizon):
        feat = make_feat(df)
        if final:
            from features_extra import add_extra_features
            feat = add_extra_features(feat, horizon)
        elif groups:
            feat = add_groups(feat, groups, horizon)
        drop = set()
        for d in drops:
            drop |= set(DROPS.get(d, [d]))
        cols = [c for c in feature_columns(feat) if c not in drop]
        params = lgbm_params()
        if seed is not None and seed != 42:
            params.update(bagging_seed=seed, feature_fraction_seed=seed)
        return fit_predict_lgbm(feat, cut, horizon, params=params, cols=cols)
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--groups", nargs="*", default=[])
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--split", default="val")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--final", action="store_true", help="features_extra.add_extra_features kullan")
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    d = load_daily()
    for s in a.seeds:
        fn = baseline_predict if a.baseline else make_predict(a.groups, a.drop, s, a.final)
        r = evaluate(d, fn, a.split, f"{a.name}#s{s}")
        print(show(r), flush=True)
        rec = {k: v for k, v in r.items() if k != "_preds"}
        rec.update(groups=a.groups, drop=a.drop, seed=s, final=a.final)
        with open(HERE / "results.jsonl", "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        if a.split == "test":
            r["_preds"].to_parquet(HERE / f"preds_{a.name}_s{s}.parquet")


if __name__ == "__main__":
    main()
