"""LightGBM tabanlı doğrudan çok ufuklu global model ve topluluk (ensemble) tahmincisi.

Forecaster sözleşmesi: ``fit_predict(history, future) -> np.ndarray``.
"""
from collections.abc import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.weekly import ALL_FEATURES, GROUPS, LEVEL_COLS, build_future_frame, build_training_frame

BASE_PARAMS: dict = {
    "objective": "l1",
    "learning_rate": 0.04,
    "n_estimators": 400,
    "num_leaves": 15,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "reg_lambda": 5.0,
    "verbose": -1,
    "n_jobs": 1,
}

# Seçilen son yapılandırma (doğrulama aşamasında belirlenir; test yalnızca bir kez bu ayarla çalıştırılır)
FINAL_CONFIG: dict = {
    "name": "lgbm_ens",
    "target": "scaled",  # y / s, s = çapa haftasındaki 26 haftalık ortalama + 1; tahmin x s
    "n_seeds": 5,
    "params": {"objective": "l1", "num_leaves": 7, "min_child_samples": 100, "n_estimators": 250},
    "kwargs": {"item_cat": True, "scale_col": "mean_26"},  # tüm öznitelik grupları, item_id kategorik, winsor yok
    # Doğrulamada harman: WAPE 50.34 -> 49.83, WAPE_4w 36.59 -> 35.82; iki dönemde de kazanç (ağırlıklar doğrulamada seçildi)
    "ensemble": {"lgbm": 0.6, "mmed_8": 0.2, "seasonal_ma_8": 0.2},
}


def _select_columns(groups: list[str] | None, normalize: bool, item_cat: bool) -> list[str]:
    cols = ALL_FEATURES if groups is None else [c for g in groups for c in GROUPS[g]]
    cols = ["h", *cols]
    if normalize:
        cols.append("log_scale")
    if item_cat:
        cols.append("item_id")
    return cols


def _scale(df: pd.DataFrame, scale_col: str) -> np.ndarray:
    """Ürün ölçeği s = çapa haftasındaki kayan istatistik + 1."""
    return df[scale_col].to_numpy(float) + 1.0


def _prepare(
    df: pd.DataFrame, normalize: bool, cols: list[str], categories: pd.Index | None, scale_col: str = "mean_13"
) -> pd.DataFrame:
    """Seviye öznitelikleri s'ye böler (normalize) ve model matrisini hazırlar."""
    x = df.copy()
    sc = _scale(df, scale_col)
    x["log_scale"] = np.log(sc)
    if normalize:
        for c in LEVEL_COLS:
            x[c] = x[c] / sc
    if categories is not None:
        x["item_id"] = pd.Categorical(x["item_id"], categories=categories)
    return x[cols]


def _fit_models(x: pd.DataFrame, y: np.ndarray, w: np.ndarray | None, params: dict, n_seeds: int) -> list[lgb.LGBMRegressor]:
    models = []
    for s in range(n_seeds):
        m = lgb.LGBMRegressor(**{**params, "random_state": 17 + s})
        m.fit(x, y, sample_weight=w)
        models.append(m)
    return models


def fit_model(
    history: pd.DataFrame,
    params: dict,
    target: str = "scaled",
    n_seeds: int = 1,
    groups: list[str] | None = None,
    item_cat: bool = False,
    winsor: float | None = None,
    normalize: bool | None = None,
    weight: str = "none",
    horizon: int = 4,
    scale_col: str = "mean_13",
) -> dict:
    """Eğitim çerçevesini kurar ve modelleri eğitir; tahmin için gerekli her şeyi sözlükte döndürür."""
    normalize = (target == "scaled") if normalize is None else normalize
    tr = build_training_frame(history, horizon)
    y = tr["y"].to_numpy(float)
    if winsor is not None:  # ürün başına eğitim verisinin (history) qty yüzdeliği; yalnızca geçmişten
        cap = history.groupby("item_id")["qty"].quantile(winsor)
        y = np.minimum(y, tr["item_id"].map(cap).to_numpy(float))
    cols = _select_columns(groups, normalize, item_cat)
    cats = pd.Index(sorted(history["item_id"].unique())) if item_cat else None
    x = _prepare(tr, normalize, cols, cats, scale_col)
    s = _scale(tr, scale_col)
    if target == "scaled":
        yt = y / s
    elif target == "log":
        yt = np.log1p(y)
    elif target == "raw":
        yt = y
    else:
        raise ValueError(target)
    w = s if weight == "scale" else None
    models = _fit_models(x, yt, w, {**BASE_PARAMS, **params}, n_seeds)
    return {"models": models, "cols": cols, "cats": cats, "normalize": normalize, "target": target, "scale_col": scale_col}


def predict_model(fm: dict, fut: pd.DataFrame) -> np.ndarray:
    """Özniteliklenmiş future çerçevesi için tahmin (negatifler 0'a kırpılır)."""
    x = _prepare(fut, fm["normalize"], fm["cols"], fm["cats"], fm["scale_col"])
    p = np.mean([m.predict(x) for m in fm["models"]], axis=0)
    if fm["target"] == "scaled":
        p = p * _scale(fut, fm["scale_col"])
    elif fm["target"] == "log":
        p = np.expm1(p)
    return np.clip(np.nan_to_num(p, nan=0.0), 0, None)


def lgbm_forecaster(params: dict | None = None, target: str = "scaled", n_seeds: int = 1, **kw) -> Callable:
    """Forecaster sözleşmesine uygun LightGBM tahmincisi (kw: groups, item_cat, winsor, normalize, weight, horizon, scale_col)."""
    params = params or {}

    def fit_predict(history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        fm = fit_model(history, params, target, n_seeds, **kw)
        return predict_model(fm, build_future_frame(history, future))

    return fit_predict


def ensemble_forecaster(members: dict[str, Callable], weights: dict[str, float]) -> Callable:
    """Üyelerin ağırlıklı ortalaması (ağırlıklar toplamı 1'e normalize edilir)."""
    tot = float(sum(weights[k] for k in members))
    assert tot > 0

    def fit_predict(history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        return sum(weights[k] / tot * np.asarray(fn(history, future), float) for k, fn in members.items())

    return fit_predict


def final_forecaster(cfg: dict | None = None) -> Callable:
    """FINAL_CONFIG'ten (veya verilen yapılandırmadan) tahminciyi kurar; topluluk ağırlıkları varsa uygular."""
    from src.models.baselines import BASELINES

    cfg = FINAL_CONFIG if cfg is None else cfg
    g = lgbm_forecaster(cfg["params"], cfg["target"], cfg.get("n_seeds", 1), **cfg.get("kwargs", {}))
    ens = cfg.get("ensemble")
    if not ens:
        return g
    members = {"lgbm": g, **{k: BASELINES[k] for k in ens if k != "lgbm"}}
    return ensemble_forecaster(members, ens)
