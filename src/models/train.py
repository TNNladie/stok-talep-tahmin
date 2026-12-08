"""Final model eğitimi ve kaydı.

Seçilen model (varsayılan: ensemble = 5 tohumlu LightGBM + açık gün medyanı harmanı) TÜM geçmiş
veriyle yeniden eğitilir ve
models/ altına kaydedilir. Güvenlik stoku için gereken ürün bazlı artık standart
sapması (sigma_e), backtest test katlarındaki tahmin hatalarından hesaplanır.

    python -m src.models.train                  # ensemble; results/predictions.parquet'ten sigma_e alır
    python -m src.models.train --model lightgbm
Çıktı: models/<model>.pkl  +  models/<model>_meta.json
ensemble için ayrıca 28 günlük toplam modeli (src/models/total.py) eğitilir: models/total.pkl.
results/forecast_next_28d.csv: üç çıktı —
  `pred`       günlük (ensemble): günlük grafik ve günlük MAE için; toplamı düşük tahmin eder,
  `pred_total` önceki toplam çıktı (ensemble_total; karşılaştırma için),
  `pred_stock` Tur 3 stok çıktısı (baz + λ × toptan, src/models/stock.py): stok önerisi bunu kullanır.
`pred_stock` kalem tablosu (data/processed/lines.parquet) varsa üretilir.
"""
import argparse
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.data.clean import ensure_is_open
from src.evaluation.backtest import clip_target, ensemble_predict, model_weights, train_matrix
from src.features.build import add_features, feature_columns, make_future_frame
from src.models.ml import FINAL_MODEL, STOCK_MODEL, TOTAL_MODEL, SeedBag, make_model
from src.models.stock import predict_stock
from src.models.total import TotalModel, fit_total_model, predict_total

MODEL_DIR = ROOT / "models"


def residual_std(preds: pd.DataFrame, model: str) -> dict[str, float]:
    p = preds[preds["model"] == model]
    return {str(k): float(v) for k, v in (p["y"] - p["pred"]).groupby(p["item_id"]).std().fillna(0).items()}


def fit_final(df: pd.DataFrame, cfg: dict, model: str = FINAL_MODEL):
    fc = cfg["forecast"]
    df = ensure_is_open(df)
    feat = add_features(df, fc["lags"], fc["rolling_windows"], fc["horizon"])
    cols = feature_columns(feat)
    train = train_matrix(feat, df["date"].max())
    y = clip_target(train, fc.get("target_clip_quantile"))
    if model == "ensemble":
        m = SeedBag("lightgbm", cfg["models"].get("lightgbm", {}), cfg.get("ensemble", {}).get("seeds", [42]))
        m.fit(train[cols].fillna(0), y, sample_weight=model_weights(train, "lightgbm", cfg))
        m.ensemble_cfg = cfg.get("ensemble", {})
    else:
        m = make_model(model, cfg["models"].get(model, {}))
        m.fit(train[cols].fillna(0), y, sample_weight=model_weights(train, model, cfg))
    return m, cols


def fit_total_final(df: pd.DataFrame, cfg: dict) -> TotalModel:
    """Toplam modelini tüm geçmişle eğitir (kesim = son gün)."""
    df = ensure_is_open(df)
    return fit_total_model(df, df["date"].max(), cfg)


def predict_future(m, df: pd.DataFrame, cfg: dict, cols: list[str], total_model: TotalModel | None = None,
                   lines: pd.DataFrame | None = None) -> pd.DataFrame:
    """Gelecek `horizon` gün tahmini. total_model verilirse `pred_total`, lines (kalem tablosu) verilirse `pred_stock`
    sütunu da eklenir (stock modeli bu çağrıda, tüm geçmişle, kaydedilmeden eğitilir: birkaç saniye)."""
    fc = cfg["forecast"]
    df = ensure_is_open(df)
    full = make_future_frame(df, fc["horizon"])
    feat = add_features(full, fc["lags"], fc["rolling_windows"], fc["horizon"])
    fut = feat[feat["date"] > df["date"].max()]
    pred = np.clip(m.predict(fut[cols].fillna(0)), 0, None)
    if getattr(m, "ensemble_cfg", None) is not None:      # ensemble: medyanla harman (kapalı gün = 0 içeride)
        pred = ensemble_predict(pred, fut, df, m.ensemble_cfg)
    else:
        pred = pred * fut["is_open"].to_numpy()
    out = pd.DataFrame({"date": fut["date"].values, "item_id": fut["item_id"].values, "pred": pred})
    if total_model is not None:
        tot = predict_total(feat, df["date"].max(), fc["horizon"], out, cfg, model=total_model, feat=feat)
        out["pred_total"] = tot["pred"].to_numpy()
    if lines is not None:
        sp = predict_stock(full[["item_id", "date", "qty", "price", "is_open"]], lines, df["date"].max(), fc["horizon"], cfg)
        out = out.merge(sp.rename(columns={"pred": "pred_stock"}), on=["item_id", "date"], how="left")
        assert out["pred_stock"].notna().all(), "pred_stock hizalanamadı"
    return out


def save(m, meta: dict, model: str, total_model: TotalModel | None = None) -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(m, MODEL_DIR / f"{model}.pkl")
    if total_model is not None:
        joblib.dump(total_model, MODEL_DIR / "total.pkl")
    (MODEL_DIR / f"{model}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load(model: str = FINAL_MODEL):
    path = MODEL_DIR / f"{model}.pkl"
    if not path.exists():
        return None, None
    meta = json.loads((MODEL_DIR / f"{model}_meta.json").read_text(encoding="utf-8"))
    return joblib.load(path), meta


def load_total() -> TotalModel | None:
    path = MODEL_DIR / "total.pkl"
    return joblib.load(path) if path.exists() else None


def load_lines(cfg: dict) -> pd.DataFrame | None:
    """İşlenmiş kalem tablosu (python -m src.pipeline üretir); yoksa None."""
    path = (ROOT / cfg["data"]["processed_path"]).parent / "lines.parquet"
    if not path.exists():
        return None
    L = pd.read_parquet(path)
    L["item_id"] = L["item_id"].astype(str)
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=FINAL_MODEL)
    args = ap.parse_args()
    cfg = load_config()
    df = pd.read_parquet(ROOT / cfg["data"]["processed_path"])
    df["item_id"] = df["item_id"].astype(str)

    m, cols = fit_final(df, cfg, args.model)
    preds_path = ROOT / "results" / "predictions.parquet"
    bt = pd.read_parquet(preds_path) if preds_path.exists() else None
    sig = residual_std(bt, args.model) if bt is not None else {}
    with_total = args.model == FINAL_MODEL
    tm = fit_total_final(df, cfg) if with_total else None
    sig_total = residual_std(bt, TOTAL_MODEL) if bt is not None and with_total else {}
    lines = load_lines(cfg) if with_total else None
    sig_stock = residual_std(bt, STOCK_MODEL) if bt is not None and with_total and lines is not None else {}
    meta = {
        "model": args.model, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "data_source": cfg["data"]["source"], "train_start": str(df["date"].min().date()),
        "train_end": str(df["date"].max().date()), "n_items": int(df["item_id"].nunique()),
        "items": sorted(df["item_id"].unique().tolist()), "features": cols,
        "params": cfg["models"].get("lightgbm" if args.model == "ensemble" else args.model, {}),
        "ensemble": cfg.get("ensemble") if args.model == "ensemble" else None,
        "sample_weight": cfg.get("sample_weight"), "forecast": cfg["forecast"], "residual_std": sig,
        "total": cfg.get("total") if with_total else None, "residual_std_total": sig_total,
        "stock": cfg.get("stock") if lines is not None else None, "residual_std_stock": sig_stock,
    }
    save(m, meta, args.model, tm)
    fut = predict_future(m, df, cfg, cols, tm, lines)
    fut.to_csv(ROOT / "results" / f"forecast_next_{cfg['forecast']['horizon']}d.csv", index=False)
    print(f"Kaydedildi: models/{args.model}.pkl  ({len(cols)} öznitelik, {meta['n_items']} ürün, "
          f"{meta['train_start']} → {meta['train_end']})")
    print(f"Gelecek {cfg['forecast']['horizon']} gün tahmini: results/forecast_next_{cfg['forecast']['horizon']}d.csv")


if __name__ == "__main__":
    main()
