"""R2-A2: fatura-kalemi sinyalleri + "baz talep + toptan sipariş" ayrıştırması.

Yeniden kullanılabilir parçalar
  load_lines()                         -> lines.parquet (temiz fatura kalemleri)
  bulk_thresholds(cut)                 -> ürün başına eşik (eğitim dönemi kalem miktarı 95. yüzdeliği; yalnızca date<=cut)
  line_series(cut, dates)              -> günlük seriler: n_lines, n_customers, qty, bulk_qty, base_qty, avg_line_qty
  new_features(cut, dates)             -> shift>=28 gecikme/kayan öznitelikleri (item_id, date, nf_*)
  bulk_expectation(cut, horizon, ...)  -> DataFrame[item_id, date, bulk_exp] (açık gün başına beklenen toptan miktar)
  base_predict(df, cut, horizon, ...)  -> baz talep tahmini (Tweedie LGBM + açık gün medyanı harmanı)
  predict(df, cut, horizon)            -> seçilen varyant (harness.evaluate uyumlu)
Kesim sonrası kalemler hiçbir yerde kullanılmaz (her fonksiyon lines'ı date<=cut ile süzer).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.harness import CFG, make_feat, lgbm_params  # noqa: E402
from src.evaluation.backtest import clip_target, train_matrix  # noqa: E402
from src.features.build import feature_columns  # noqa: E402
from src.models.baselines import open_median_level  # noqa: E402
from src.models.ml import SeedBag, time_weights  # noqa: E402

HERE = Path(__file__).parent
BULK_Q = 0.95
SHIFT = 28
_LINES = None


def load_lines() -> pd.DataFrame:
    global _LINES
    if _LINES is None:
        _LINES = pd.read_parquet(HERE / "lines.parquet")
    return _LINES


def bulk_thresholds(cut, q: float = BULK_Q) -> pd.Series:
    L = load_lines()
    L = L[L["date"] <= cut]
    return L.groupby("item_id")["qty"].quantile(q)


def line_series(cut, dates: pd.DatetimeIndex, data_until=None, q: float = BULK_Q) -> dict[str, pd.DataFrame]:
    """Geniş tablolar (satır=gün, sütun=ürün). Eşik daima date<=cut verisinden; seriler date<=data_until
    (varsayılan cut) kalemlerinden. data_until>cut yalnızca sızıntı testi içindir. Sonrası NaN."""
    data_until = cut if data_until is None else data_until
    thr = bulk_thresholds(cut, q)
    L = load_lines()
    L = L[L["date"] <= data_until].copy()
    L["bulk"] = np.where(L["qty"] > L["item_id"].map(thr), L["qty"], 0.0)
    g = L.groupby(["item_id", "date"])
    agg = pd.DataFrame({"n_lines": g.size(), "n_customers": g["customer_id"].nunique(),
                        "qty": g["qty"].sum(), "bulk_qty": g["bulk"].sum()})
    items = sorted(thr.index)
    out = {}
    for c in agg.columns:
        w = agg[c].unstack(0).reindex(index=dates, columns=items)
        w[w.index <= data_until] = w[w.index <= data_until].fillna(0.0)
        out[c] = w
    out["base_qty"] = out["qty"] - out["bulk_qty"]
    return out


def new_features(cut, dates: pd.DatetimeIndex, data_until=None) -> pd.DataFrame:
    S = line_series(cut, dates, data_until)
    s = {k: v.shift(SHIFT) for k, v in S.items()}          # t-28'e kadar olan değerler
    new = {}
    for k in ("n_lines", "n_customers", "bulk_qty", "base_qty"):
        new[f"nf_{k}_lag28"] = s[k]
        for w in (28, 91):
            new[f"nf_{k}_r{w}"] = s[k].rolling(w, min_periods=1).mean()
    for w in (28, 91):
        ql = s["qty"].rolling(w, min_periods=1).sum()
        nl = s["n_lines"].rolling(w, min_periods=1).sum()
        new[f"nf_avg_line_r{w}"] = ql / nl.where(nl > 0)
        new[f"nf_bulk_share_r{w}"] = s["bulk_qty"].rolling(w, min_periods=1).sum() / ql.where(ql > 0)
        new[f"nf_lines_per_cust_r{w}"] = nl / s["n_customers"].rolling(w, min_periods=1).sum().where(lambda x: x > 0)
    new["nf_bulk_freq_r91"] = (s["bulk_qty"] > 0).astype(float).where(s["bulk_qty"].notna()).rolling(91, min_periods=1).mean()
    parts = [w.stack().rename(k) for k, w in new.items()]
    f = pd.concat(parts, axis=1)
    f.index.names = ["date", "item_id"]
    return f.reset_index()


def _is_open(df: pd.DataFrame | None, cut, horizon) -> pd.DataFrame:
    if df is None:
        df = pd.read_parquet(ROOT / CFG["data"]["processed_path"])
    return df[(df["date"] > cut) & (df["date"] <= cut + pd.Timedelta(days=horizon))][["item_id", "date", "is_open"]]


def bulk_expectation(cut, horizon: int, df: pd.DataFrame | None = None, window: int | str = 182) -> pd.DataFrame:
    """Ürün başına beklenen toptan miktar / AÇIK gün = son `window` günün bulk toplamı / o penceredeki açık gün
    sayısı (= P(bulk>0) × ortalama bulk büyüklüğü). window="avg": 91/182/365 ortalaması. Kapalı günlerde 0.
    df: is_open takvimi için (yoksa daily.parquet)."""
    hist = pd.read_parquet(ROOT / CFG["data"]["processed_path"], columns=["item_id", "date", "is_open"])
    hist = hist[hist["date"] <= cut]
    S = line_series(cut, pd.date_range(hist["date"].min(), cut, freq="D"))
    b = S["bulk_qty"]
    op = hist.drop_duplicates("date").set_index("date")["is_open"].reindex(b.index).fillna(1)
    wins = (91, 182, 365) if window == "avg" else (int(window),)
    est = sum(b.tail(w).sum() / max(op.tail(w).sum(), 1) for w in wins) / len(wins)
    fut = _is_open(df, cut, horizon)
    fut["bulk_exp"] = fut["item_id"].map(est).fillna(0.0).to_numpy() * fut["is_open"].to_numpy()
    return fut[["item_id", "date", "bulk_exp"]].reset_index(drop=True)


def _target_frame(df: pd.DataFrame, cut, target: str, use_new: bool) -> pd.DataFrame:
    d = df.copy()
    dates = pd.date_range(d["date"].min(), d["date"].max(), freq="D")
    if target == "base":
        S = line_series(cut, dates)
        base = S["base_qty"].stack().rename("base").reset_index()
        base.columns = ["date", "item_id", "base"]
        d = d.merge(base, on=["date", "item_id"], how="left")
        d["qty"] = np.where(d["date"] <= cut, d["base"], np.nan)
        d = d.drop(columns="base")
    feat = make_feat(d)
    if use_new:
        nf = new_features(cut, dates)
        feat = feat.merge(nf, on=["date", "item_id"], how="left")
    return feat


def lgbm_component(df, cut, horizon, target="qty", use_new=False, seeds=(42,)) -> pd.DataFrame:
    """LightGBM (CFG ayarı, zaman ağırlığı yarı ömür 180, clip 0.99). Çıktı: item_id,date,pred,is_open (kapalı=0 DEĞİL)."""
    feat = _target_frame(df, cut, target, use_new)
    cols = feature_columns(feat)
    train = train_matrix(feat, cut)
    test = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=horizon))]
    y = clip_target(train, CFG["forecast"].get("target_clip_quantile"))
    w = time_weights(train["date"], CFG["sample_weight"]["half_life_days"])
    m = SeedBag("lightgbm", lgbm_params(), seeds)
    m.fit(train[cols].fillna(0), y, sample_weight=w)
    pred = np.clip(m.predict(test[cols].fillna(0)), 0, None)
    return pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values, "pred": pred,
                         "is_open": test["is_open"].values})


def median_component(df, cut, horizon, target="qty") -> pd.DataFrame:
    h = df[df["date"] <= cut][["item_id", "date", "qty", "is_open"]]
    if target == "base":
        S = line_series(cut, pd.date_range(h["date"].min(), cut, freq="D"))
        b = S["base_qty"].stack().rename("qty").reset_index()
        b.columns = ["date", "item_id", "qty"]
        h = h.drop(columns="qty").merge(b, on=["date", "item_id"], how="left")
    lvl = open_median_level(h, CFG["ensemble"]["median_window"])
    fut = df[(df["date"] > cut) & (df["date"] <= cut + pd.Timedelta(days=horizon))][["item_id", "date", "is_open"]].copy()
    fut["med"] = fut["item_id"].map(lvl).fillna(0).to_numpy()
    return fut


def blend(lg: pd.DataFrame, md: pd.DataFrame, w: float | None = None) -> pd.DataFrame:
    w = CFG["ensemble"]["median_weight"] if w is None else w
    m = lg.merge(md[["item_id", "date", "med"]], on=["item_id", "date"])
    m["pred"] = ((1 - w) * m["pred"] + w * m["med"]) * m["is_open"]
    return m[["item_id", "date", "pred"]]


def base_predict(df, cut, horizon, target="base", use_new=False, seeds=(42,)) -> pd.DataFrame:
    """Baz talep: 0.6×LGBM + 0.4×açık gün medyanı (hedef = base_qty), kapalı gün 0."""
    return blend(lgbm_component(df, cut, horizon, target, use_new, seeds), median_component(df, cut, horizon, target))


def combine(base: pd.DataFrame, bulk: pd.DataFrame, lam: float) -> pd.DataFrame:
    m = base.merge(bulk, on=["item_id", "date"])
    m["pred"] = m["pred"] + lam * m["bulk_exp"]
    return m[["item_id", "date", "pred"]]


# ---- Seçilen varyant (SONUC.md'de belirlenir) ----
SELECTED = dict(target="base", use_new=False, lam=0.5, window=182, seeds=(42, 1, 2, 3, 4))


def predict(df, cut, horizon, **kw) -> pd.DataFrame:
    c = {**SELECTED, **kw}
    b = base_predict(df, cut, horizon, c["target"], c["use_new"], c["seeds"])
    if c["lam"] == 0:
        return b
    return combine(b, bulk_expectation(cut, horizon, df, c["window"]), c["lam"])
