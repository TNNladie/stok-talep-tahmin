"""Zaman bazlı genişleyen pencere doğrulaması.

Kat k için: eğitim = test başlangıcından önceki tüm günler, test = sonraki `horizon` gün.
Katlar sondan geriye doğru dizilir; rastgele bölme YOKTUR.
`offset` > 0 verilirse son `offset` kat atlanır — hiperparametre ayarı bu "doğrulama
katlarında" yapılır, böylece raporlanan test katları ayar sırasında hiç görülmez.
"""
import numpy as np
import pandas as pd

from src.evaluation.metrics import all_metrics, wape_total
from src.features.build import add_features, feature_columns
from src.models.baselines import BASELINES, open_median_level
from src.models.ml import ML_MODELS, SeedBag, make_model, time_weights
from src.models.total import fit_total_model, predict_total


def fold_cutoffs(dates: pd.Series, horizon: int, n_folds: int, offset: int = 0) -> list[pd.Timestamp]:
    last = dates.max()
    return [last - pd.Timedelta(days=horizon * (k + offset)) for k in range(n_folds, 0, -1)]


def clip_target(train: pd.DataFrame, q: float | None) -> pd.Series:
    """Eğitim hedefini ürün bazında q yüzdeliğinde kırpar (tek seferlik toptan siparişler).
    Yüzdelik yalnızca eğitim verisinden hesaplanır; test hedefi asla kırpılmaz."""
    if not q:
        return train["qty"]
    cap = train.groupby("item_id")["qty"].transform(lambda s: s.quantile(q))
    return train["qty"].clip(upper=cap)


def run_baselines(df: pd.DataFrame, cutoff: pd.Timestamp, horizon: int) -> pd.DataFrame:
    rows = []
    if "is_open" in df:                       # açık gün medyanı (MM-28): kapalı günlerde 0
        test = df[(df["date"] > cutoff) & (df["date"] <= cutoff + pd.Timedelta(days=horizon))]
        lvl = open_median_level(df[df["date"] <= cutoff], 28)
        rows.append(pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values,
                                  "y": test["qty"].values, "model": "mm_28_open",
                                  "pred": test["item_id"].map(lvl).to_numpy() * test["is_open"].to_numpy()}))
    for item, g in df.groupby("item_id"):
        g = g.sort_values("date")
        hist = g[g["date"] <= cutoff]["qty"].to_numpy()
        test = g[(g["date"] > cutoff) & (g["date"] <= cutoff + pd.Timedelta(days=horizon))]
        for name, fn in BASELINES.items():
            rows.append(pd.DataFrame({"item_id": item, "date": test["date"].values, "y": test["qty"].values,
                                      "pred": fn(hist, len(test)), "model": name}))
    return pd.concat(rows, ignore_index=True)


def train_matrix(feat: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    cols = feature_columns(feat)
    return feat[(feat["date"] <= cutoff) & feat["qty"].notna()].dropna(subset=[c for c in cols if c.startswith("lag_")])


def model_weights(train: pd.DataFrame, name: str, cfg: dict) -> np.ndarray | None:
    """Zaman ağırlığı yalnızca config'te listelenen modellere uygulanır (doğrulamada seçildi)."""
    w = cfg.get("sample_weight", {}) or {}
    return time_weights(train["date"], w.get("half_life_days")) if name in w.get("models", []) else None


def ensemble_predict(bag_pred: np.ndarray, test: pd.DataFrame, hist: pd.DataFrame, ens: dict) -> np.ndarray:
    """(1-w)·LightGBM-torba + w·açık gün medyanı; kapalı günlerde 0."""
    med = test["item_id"].map(open_median_level(hist, ens.get("median_window", 28))).fillna(0).to_numpy()
    w = ens.get("median_weight", 0.4)
    return ((1 - w) * bag_pred + w * med) * test["is_open"].to_numpy()


def run_ml(feat: pd.DataFrame, cutoff: pd.Timestamp, horizon: int, model_cfg: dict, models=ML_MODELS,
           clip_q: float | None = None, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or {}
    cols = feature_columns(feat)
    train = train_matrix(feat, cutoff)
    test = feat[(feat["date"] > cutoff) & (feat["date"] <= cutoff + pd.Timedelta(days=horizon))]
    y_train = clip_target(train, clip_q)
    out = []
    ens_pred = None                       # ensemble ve ensemble_total aynı günlük tahmini paylaşır
    for name in models:
        if name in ("ensemble", "ensemble_total"):
            if ens_pred is None:
                ens = cfg.get("ensemble", {})
                m = SeedBag("lightgbm", model_cfg.get("lightgbm", {}), ens.get("seeds", [42, 1, 2, 3, 4]))
                m.fit(train[cols].fillna(0), y_train, sample_weight=model_weights(train, "lightgbm", cfg))
                bag = np.clip(m.predict(test[cols].fillna(0)), 0, None)
                ens_pred = ensemble_predict(bag, test, feat[feat["date"] <= cutoff], ens)
            pred = ens_pred
            if name == "ensemble_total":
                # toplam çıktı: T̂ (ufuk toplamı) ile ölçeklenmiş günlük dağılım; kesim sonrası qty içeride maskelenir
                fin = pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values, "pred": ens_pred})
                tm = fit_total_model(feat, cutoff, cfg, feat=feat)
                tot = predict_total(feat, cutoff, horizon, fin, cfg, model=tm, feat=feat)
                pred = tot["pred"].to_numpy()
        else:
            m = make_model(name, model_cfg.get(name, {}))
            m.fit(train[cols].fillna(0), y_train, sample_weight=model_weights(train, name, cfg))
            pred = np.clip(m.predict(test[cols].fillna(0)), 0, None)
            if "is_open" in test:                     # mağaza takvimi önceden bilinir: kapalı gün = 0
                pred = pred * test["is_open"].to_numpy()
        out.append(pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values,
                                 "y": test["qty"].values, "pred": pred, "model": name}))
    return pd.concat(out, ignore_index=True)


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    rows = [{"model": m, "fold": f, **all_metrics(g["y"], g["pred"]), "WAPE_28g": wape_total(g)}
            for (m, f), g in preds.groupby(["model", "fold"])]
    return pd.DataFrame(rows).drop(columns="fold").groupby("model").mean().sort_values("MAE")


def backtest(df: pd.DataFrame, cfg: dict, models=ML_MODELS, offset: int = 0,
             baselines: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tüm katlarda tahminleri ve model bazında ortalama metrikleri döndürür."""
    fc = cfg["forecast"]
    h, k = fc["horizon"], fc["n_folds"]
    feat = add_features(df, fc["lags"], fc["rolling_windows"], h)
    preds = []
    for i, cut in enumerate(fold_cutoffs(df["date"], h, k, offset)):
        parts = [run_ml(feat, cut, h, cfg["models"], models, fc.get("target_clip_quantile"), cfg)]
        if baselines:
            parts.insert(0, run_baselines(df, cut, h))
        p = pd.concat(parts)
        p["fold"] = i
        preds.append(p)
    preds = pd.concat(preds, ignore_index=True)
    return preds, summarize(preds)
