"""Tek giriş noktası: veri -> temizleme -> temel yöntemler -> son model (test) -> stok simülasyonu -> şekiller.

    python -m src.pipeline             # tam akış (results/ ve reports/ altına yazar)
    python -m src.pipeline --forecast  # tüm haftalarla eğitilmiş modelle sonraki 4 hafta + sipariş önerisi
    python -m src.pipeline --demo      # internetsiz, sentetik veriyle hızlı akış (results_demo klasörü)
"""
import argparse
import copy
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.data.demo import make_demo_weekly
from src.evaluation.backtest import evaluate, origins_from_config, run_backtest
from src.inventory import simulate
from src.inventory.policy import recommend
from src.models import gbm
from src.models.baselines import BASELINES


def run_data(cfg: dict) -> None:
    """İndirme (dosya varsa atlanır) ve temizleme."""
    from src.data import clean, download

    download.download_raw(cfg)
    download.xlsx_to_parquet(cfg)
    clean.run(cfg)


def run_full() -> None:
    """Gerçek veri: veri adımları, temel yöntemler, son model testi (+şekiller), stok simülasyonu."""
    from src import evaluate_baselines, train_model

    cfg = load_config()
    t0 = time.time()
    run_data(cfg)
    evaluate_baselines.main()
    train_model.run_test()  # tahminler, karşılaştırma tabloları ve model şekilleri
    print(simulate.run(cfg=cfg).round(3).to_string(index=False))
    print(f"Toplam süre: {time.time() - t0:.0f} sn")


def fast_config(n_estimators: int = 20) -> dict:
    """FINAL_CONFIG'in hızlı (demo/test) sürümü: tek tohum, az ağaç."""
    c = copy.deepcopy(gbm.FINAL_CONFIG)
    c["n_seeds"] = 1
    c["params"] = {**c["params"], "n_estimators": n_estimators, "min_child_samples": 20}
    return c


def run_demo(out_dir: str | Path | None = None, n_estimators: int = 20) -> Path:
    """Sentetik veriyle tüm akış; çıktılar out_dir altında (varsayılan: geçici klasör/results_demo)."""
    cfg = load_config()
    out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp()) / "results_demo"
    out.mkdir(parents=True, exist_ok=True)
    weekly = make_demo_weekly()
    H, step = cfg["forecast"]["horizon_weeks"], cfg["forecast"]["step_weeks"]
    name = gbm.FINAL_CONFIG["name"]
    fcs = {**{k: BASELINES[k] for k in ("mmed_8", "ma_8", "croston_sba")}, name: gbm.final_forecaster(fast_config(n_estimators))}
    for split in ("validation", "test"):
        origins = origins_from_config(weekly["week"], cfg["backtest"][split], H, step)
        preds = run_backtest(weekly, fcs, origins, H)
        preds["split"] = split
        preds.to_parquet(out / f"predictions_{split}.parquet", index=False)
        evaluate(preds)["overall"].round(3).to_csv(out / f"model_comparison_{split}.csv", index=False)
    summary = simulate.run(out, out / "figures", weekly=weekly, cfg=cfg)
    print(summary.round(3).to_string(index=False))
    return out


def run_forecast(out_path: str | Path | None = None) -> pd.DataFrame:
    """Son modeli tüm haftalarla eğitir; son veri haftasından sonraki 4 hafta için tahmin ve sipariş önerisi yazar.

    Eldeki stok bilinmediği için on_hand = 0 varsayılır (order_qty = order_up_to).
    """
    cfg = load_config()
    inv, H = cfg["inventory"], cfg["forecast"]["horizon_weeks"]
    weekly = pd.read_parquet(ROOT / cfg["data"]["weekly_path"])
    weekly["week"] = pd.to_datetime(weekly["week"])
    last = weekly["week"].max()
    items = sorted(weekly["item_id"].unique())
    fut = pd.DataFrame({"item_id": np.repeat(items, H), "h": np.tile(np.arange(1, H + 1), len(items))})
    fut["week"] = last + pd.to_timedelta(fut["h"] * 7, unit="D")
    fut["pred"] = np.asarray(gbm.final_forecaster()(weekly, fut[["item_id", "week", "h"]].copy()), float)
    val = pd.read_parquet(ROOT / "results" / "predictions_validation.parquet")
    sd = simulate.residual_std_by_item(val, gbm.FINAL_CONFIG["name"])
    desc = pd.read_parquet(ROOT / cfg["data"]["items_path"]).set_index("item_id")["description"]
    rows = []
    for item, g in fut.sort_values(["item_id", "h"]).groupby("item_id"):
        f = g["pred"].to_numpy()
        s = float(sd.get(item, sd.mean()))
        r = recommend(f, s, 0.0, inv["lead_time_days"], inv["review_period_days"], inv["service_level"])
        row = {"item_id": item, "description": desc.get(item, ""), "last_data_week": last.date().isoformat()}
        row.update({f"forecast_w{h}": f[h - 1] for h in range(1, H + 1)})
        row.update(forecast_total_4w=f.sum(), residual_std_week=s, safety_stock=r.safety_stock,
                   reorder_point=r.reorder_point, order_up_to=r.order_up_to, order_qty=r.order_qty)
        rows.append(row)
    df = pd.DataFrame(rows)
    path = Path(out_path) if out_path else ROOT / "results" / "forecast_next_4w.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(path, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--forecast", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.demo:
        print("Demo çıktıları:", run_demo())
    elif a.forecast:
        df = run_forecast()
        print(f"{len(df)} ürün, 4 haftalık toplam tahmin: {df['forecast_total_4w'].sum():,.0f} adet")
    else:
        run_full()
    print(f"Süre: {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
