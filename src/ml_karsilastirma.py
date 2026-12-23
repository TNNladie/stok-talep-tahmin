"""Makine öğrenmesi karşılaştırması: Random Forest, XGBoost ve LightGBM (basit yöntemlerle birlikte, MAPE dahil).

    python -m src.ml_karsilastirma          # gerçek veri; önce: python -m src.data.download ve python -m src.data.clean
    python -m src.ml_karsilastirma --demo   # internetsiz, sentetik veri (sayılar rapora yazılmaz)

Üç model aynı öznitelikleri, aynı ölçekli hedefi (y / s) ve aynı origin'leri kullanır. Ayarlar önceden sabittir;
test sonucuna bakılarak değiştirilmez. Çıktı: results/ml_karsilastirma_validation.csv ve ..._test.csv
"""
import argparse
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.config import ROOT, load_config
from src.data.demo import make_demo_weekly
from src.evaluation.backtest import evaluate
from src.evaluation.metrics import mape
from src.features.weekly import build_future_frame, build_training_frame
from src.models import gbm
from src.models.baselines import BASELINES
from src.train_model import get_origins, load_weekly, parallel_backtest

SCALE_COL = "mean_26"
BASIT = ("naive", "ma_4", "ma_8", "mmed_8", "seasonal_naive_52", "seasonal_ma_8", "croston_sba")


def random_forest() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.33, max_samples=0.3,
                                 n_jobs=1, random_state=17)


def xgboost() -> XGBRegressor:
    return XGBRegressor(objective="reg:absoluteerror", n_estimators=250, learning_rate=0.04, max_depth=4,
                        min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                        tree_method="hist", n_jobs=1, random_state=17)


def _matrix(df: pd.DataFrame, items: pd.Index) -> pd.DataFrame:
    """LightGBM ile aynı öznitelikler; ürün kodu bu modeller için tam sayıya çevrilir."""
    cols = gbm._select_columns(None, True, False)
    x = gbm._prepare(df, True, cols, None, SCALE_COL)
    return x.assign(item_code=items.get_indexer(df["item_id"])).astype(float)


def sk_forecaster(make_model: Callable) -> Callable:
    """fit/predict arayüzlü bir modeli projenin tahminci sözleşmesine uydurur."""

    def fit_predict(history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        items = pd.Index(sorted(history["item_id"].unique()))
        horizon = int(future["h"].max())
        tr = build_training_frame(history, horizon)
        model = make_model()
        model.fit(_matrix(tr, items), tr["y"].to_numpy(float) / gbm._scale(tr, SCALE_COL))
        fut = build_future_frame(history, future)
        return np.clip(model.predict(_matrix(fut, items)) * gbm._scale(fut, SCALE_COL), 0, None)

    return fit_predict


def forecasters() -> dict[str, Callable]:
    c = gbm.FINAL_CONFIG
    return {
        **{k: BASELINES[k] for k in BASIT},
        "random_forest": sk_forecaster(random_forest),
        "xgboost": sk_forecaster(xgboost),
        "lgbm": gbm.lgbm_forecaster(c["params"], c["target"], c["n_seeds"], **c["kwargs"]),
        c["name"]: gbm.final_forecaster(),
    }


def compare(preds: pd.DataFrame) -> pd.DataFrame:
    """Genel ölçütler + MAPE. MAPE yalnızca satışı > 0 olan satırlarda hesaplanır; dışlanan pay ayrı sütundadır."""
    out = evaluate(preds)["overall"]
    out["MAPE"] = out["model"].map({m: mape(g["y"], g["pred"]) for m, g in preds.groupby("model")})
    out["sifir_satis_payi_%"] = 100 * float((preds["y"] == 0).mean())
    return out.round(3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    weekly = make_demo_weekly() if a.demo else load_weekly()
    horizon = load_config()["forecast"]["horizon_weeks"]
    for split in ("validation", "test"):
        t0 = time.time()
        origins = get_origins(weekly, split)
        if a.demo:
            origins = origins[-3:]
        res = compare(parallel_backtest(weekly, forecasters(), origins, horizon))
        print(f"\n== {split}{' (DEMO, sentetik veri)' if a.demo else ''}: {len(origins)} origin, {time.time() - t0:.0f} sn ==")
        print(res.to_string(index=False), flush=True)
        if not a.demo:
            res.to_csv(ROOT / "results" / f"ml_karsilastirma_{split}.csv", index=False)


if __name__ == "__main__":
    main()
