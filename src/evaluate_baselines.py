"""Temel yöntemleri doğrulama ve test origin'lerinde değerlendirir: python -m src.evaluate_baselines"""
import sys
import time

import pandas as pd

from src.config import ROOT, load_config
from src.evaluation.backtest import evaluate, origins_from_config, run_backtest
from src.models.baselines import BASELINES


def main(weekly_path=None, out_dir=None) -> None:
    cfg = load_config()
    path = ROOT / (weekly_path or cfg["data"]["weekly_path"])
    if not path.exists():
        print(f"Haftalık veri bulunamadı: {path}. Önce veri hattını çalıştırın.")
        sys.exit(1)
    out = ROOT / (out_dir or "results")
    out.mkdir(parents=True, exist_ok=True)
    weekly = pd.read_parquet(path)
    weekly["week"] = pd.to_datetime(weekly["week"])
    fc, bt = cfg["forecast"], cfg["backtest"]
    H, step = fc["horizon_weeks"], fc["step_weeks"]
    all_preds = []
    for split in ["validation", "test"]:
        t0 = time.time()
        origins = origins_from_config(weekly["week"], bt[split], H, step)
        preds = run_backtest(weekly, BASELINES, origins, H)
        preds["split"] = split
        all_preds.append(preds)
        res = evaluate(preds)
        table = res["overall"].round(3)
        table.to_csv(out / f"baselines_{split}.csv", index=False)
        print(f"\n== {split} ({len(origins)} origin, {time.time() - t0:.0f} sn) ==")
        print(table.to_string(index=False))
    pd.concat(all_preds, ignore_index=True).to_parquet(out / "baseline_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
