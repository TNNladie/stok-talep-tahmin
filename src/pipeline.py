"""Tek giriş noktası: veri -> temizleme -> temel yöntemler -> son model (test) -> stok simülasyonu -> şekiller.

    python -m src.pipeline             # tam akış (results/ ve reports/ altına yazar)
    python -m src.pipeline --forecast  # tüm haftalarla eğitilmiş modelle sonraki 4 hafta + sipariş önerisi
    python -m src.pipeline --demo      # internetsiz, sentetik veriyle hızlı akış (results_demo klasörü)
"""
import argparse
import copy
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.data.demo import make_demo_weekly
from src.evaluation.backtest import evaluate, origins_from_config, run_backtest
from src.inventory import simulate
from src.inventory.policy import empirical_tail_quantile, recommend, recommend_quantile
from src.models import gbm
from src.models import quantile as qmod
from src.models.baselines import BASELINES


def run_data(cfg: dict) -> None:
    """İndirme (dosya varsa atlanır) ve temizleme."""
    from src.data import clean, download

    download.download_raw(cfg)
    download.xlsx_to_parquet(cfg)
    clean.run(cfg)


def check_quantile_fresh() -> list[str]:
    """Kuantil çıktıları nokta model tahminlerinden eskiyse uyarı metinleri döndürür (boşsa güncel).

    Kuantil doğrulama çıktısı predictions_validation.parquet'ten, test çıktıları predictions_test.parquet'ten eski olmamalıdır.
    """
    res = ROOT / "results"
    pairs = [("quantile_validation.csv", "predictions_validation.parquet"), ("quantile_test.csv", "predictions_test.parquet"),
             ("quantile_total_test.parquet", "predictions_test.parquet")]
    out = []
    for q, pt in pairs:
        if not (res / q).exists():
            out.append(f"results/{q} yok")
        elif (res / q).stat().st_mtime < (res / pt).stat().st_mtime:
            out.append(f"results/{q}, results/{pt} dosyasından eski")
    return out


def run_full() -> None:
    """Gerçek veri: veri adımları, temel yöntemler, son model testi (+şekiller), kuantil aşamaları, stok simülasyonu."""
    from src import evaluate_baselines, train_model

    cfg = load_config()
    t0 = time.time()
    run_data(cfg)
    evaluate_baselines.main()
    train_model.run_test()  # tahminler, karşılaştırma tabloları ve model şekilleri
    qmod.run_validation()  # kuantil yöntem seçimi (yalnızca doğrulama)
    qmod.run_test()  # seçilen yöntemle test kuantilleri; simülasyonun kuantil politikası bunlara dayanır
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

    Eldeki stok bilinmediği için on_hand = 0 varsayılır (order_qty = order_up_to). Kuantil sütunları doğrulamada seçilen
    yöntemle (results/quantile_validation.csv) üretilir.
    """
    cfg = load_config()
    stale = check_quantile_fresh()
    if stale:
        print("UYARI: kuantil çıktıları güncel olmayabilir (" + "; ".join(stale) + ").")
        print("`python -m src.pipeline` ya da `make quantile` çalıştırın.")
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
    wq, tq = qmod.forecast_next(weekly, fut[["item_id", "week", "h"]], fut["pred"].to_numpy())
    wq, tq = wq.set_index(["item_id", "h"]), tq.set_index(["item_id", "k"])
    info = qmod.forecast_pool_info(weekly, H)
    emp_ok = qmod.selected_method() == "residual"  # deneysel q99 artık havuzuna dayanır
    scale = qmod._naive_scale(weekly)
    lead = inv["lead_time_days"]
    levels = [float(c[1:]) / 100 for c in qmod.QCOLS]
    rows = []
    for item, g in fut.sort_values(["item_id", "h"]).groupby("item_id"):
        f = g["pred"].to_numpy()
        s = float(sd.get(item, sd.mean()))
        r = recommend(f, s, 0.0, lead, inv["review_period_days"], inv["service_level"])
        row = {"item_id": item, "description": desc.get(item, ""), "last_data_week": last.date().isoformat()}
        row.update({f"forecast_w{h}": f[h - 1] for h in range(1, H + 1)})
        row.update(forecast_total_4w=f.sum(), residual_std_week=s, safety_stock=r.safety_stock,
                   reorder_point=r.reorder_point, order_up_to=r.order_up_to, order_qty=r.order_qty)
        for h in range(1, H + 1):  # olasılıksal tahmin: haftalık q05 ... q95
            row.update({f"forecast_w{h}_{c}": wq.loc[(item, h), c] for c in qmod.QCOLS})
        for k in (2, 3):
            row.update({f"total_{k}w_{c}": tq.loc[(item, k), c] for c in qmod.QCOLS})
        row.update({f"total_4w_{c}": tq.loc[(item, 4), c] for c in ("q10", "q50", "q90")})
        for k, suffix, lead_days in ((2, "", lead), (3, "_l2", 2 * lead)):
            tot = dict(zip(levels, tq.loc[(item, k), qmod.QCOLS]))
            q99 = None
            if emp_ok and item in scale.index:  # havuz >= 500 artık ise deneysel q99, değilse normal kuyruk
                q99 = empirical_tail_quantile(float(f[:k].sum()), float(scale[item]), info["total_residuals"][k], 0.99)
            if q99 is not None:
                tot[0.99] = max(q99, tot[0.95])
            row[f"total_{k}w_q99"] = tot.get(0.99, np.nan)
            for sl in (0.90, 0.95, 0.99):  # kuantil politikası (koruma süresi = k hafta toplam talep)
                p_weeks = (lead_days + inv["review_period_days"]) / 7.0
                rq = recommend_quantile(tot, sl, 0.0, lead_days, inv["review_period_days"], p_weeks)
                row[f"order_up_to_{round(sl * 100)}{suffix}"] = rq.order_up_to
                row[f"safety_stock_{round(sl * 100)}{suffix}"] = rq.safety_stock
        rows.append(row)
    df = pd.DataFrame(rows)
    path = Path(out_path) if out_path else ROOT / "results" / "forecast_next_4w.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(path, index=False)
    params = {"rho": round(info["rho"], 4), "n_pairs": info["n_pairs"], "last_data_week": last.date().isoformat(),
              "yontem": "ardışık haftalar arası artık Spearman korelasyonundan Gauss kopula (2 sin(pi*rho_s/6))"}
    (path.parent / "mc_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
