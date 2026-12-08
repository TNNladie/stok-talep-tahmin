"""R3-L2: talebi BAZ (küçük kalemler) + TOPTAN (büyük kalemler) olarak ayrıştırıp ayrı modelleyen hat.

Genel API (harness_v2.evaluate_v2 uyumlu: fn(df, cut, horizon) -> DataFrame[item_id, date, pred]):
  predict(df, cut, horizon)        seçilen toplam varyantı (SELECTED): baz + lam*toptan, isteğe bağlı kalibrasyon
  predict_base(df, cut, horizon)   yalnızca baz bileşen
  predict_bulk(df, cut, horizon)   yalnızca toptan bileşen (beklenen günlük hacim)
  make_predict(**cfg)              deneme amaçlı; cfg anahtarları DEFAULT'ta

Sızıntı kuralları
  * lines.parquet her çağrıda date<=cut ile süzülür ve assert edilir.
  * toptan eşiği (sabit 200 veya ürün bazında p95) yalnızca date<=cut kalemlerinden.
  * df'deki qty/price kesimden sonra maskelenir (NaN). Yalnızca is_open takvimi gelecekte bilinir.
  * Tüm öznitelikler t-28 veya daha eski veriden (store sezon öznitelikleri shift>=28; geçen yıl shift>=350).
  * Kalibrasyon yalnızca kesimden önce biten 28 günlük pencerelerin (cut-28j, cut-28j+28] gerçeğini kullanır.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.harness import CFG, make_feat  # noqa: E402
from src.evaluation.backtest import clip_target, train_matrix  # noqa: E402
from src.features.build import feature_columns  # noqa: E402
from src.models.ml import SeedBag, time_weights  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
LINES_PATH = ROOT / "experiments" / "r2_a2" / "lines.parquet"
USE_CACHE = True
_LINES = None
_LINES_OVERRIDE = None   # sızıntı testi için

DEFAULT = dict(
    thr="fixed200",          # "fixed200" | "p95" (ürün bazında eğitim dönemi kalem p95)
    objective="poisson",     # "poisson" | "tweedie"
    tw_power=1.2,
    clip_q=None,             # baz hedefi kırpma (None = kırpmasız)
    half_life=180,           # zaman ağırlığı yarı ömrü (None = yok)
    offset=None,             # None | "roll_mean_28" | "roll_mean_91" | "ewm_28" ...: log(ofset+eps) init_score (Poisson/Tweedie log bağı)
    off_eps=0.5,
    ma_beta=0.0,             # baz tahminini son ma_w açık günün baz ortalamasıyla harmanlama ağırlığı
    ma_w=91,
    only=None,               # öznitelik beyaz listesi (None = hepsi)
    drop=(),                 # düşürülecek öznitelik adları
    feats="store",           # "basic" (add_features+extra) | "store" (+ mağaza sezon öznitelikleri)
    seeds=(42,),
    lgb={},                  # LightGBM parametre geçersiz kılmaları
    # toptan
    bulk_mode="shrunk",      # "shrunk" | "lgbm"
    bulk_w=182,              # açık gün penceresi
    bulk_s=0.3,              # mağaza ortalamasına büzme ağırlığı
    bulk_season=0.0,         # sezon indeksi üssü (0 = kapalı)
    lam=1.0,
    # kalibrasyon
    calib_k=0,               # 0 = yok; son k kesimin gerçek/tahmin oranı
    calib_a=1.0,             # büzme: r' = 1 + a (r - 1)
    calib_target="base",     # "base" (yalnızca baz çarpılır)
)


# ------------------------------------------------------------------ veri
def load_lines() -> pd.DataFrame:
    global _LINES
    if _LINES_OVERRIDE is not None:
        return _LINES_OVERRIDE
    if _LINES is None:
        _LINES = pd.read_parquet(LINES_PATH)
    return _LINES


def lines_upto(cut) -> pd.DataFrame:
    L = load_lines()
    L = L[L["date"] <= cut]
    assert len(L) == 0 or L["date"].max() <= cut, "kesim sonrası kalem sızdı"
    return L


def _mask(df: pd.DataFrame, cut) -> pd.DataFrame:
    d = df[["item_id", "date", "qty", "price", "is_open"]].copy()
    post = d["date"] > cut
    d.loc[post, ["qty", "price"]] = np.nan
    return d


def bulk_series(cut, thr: str) -> pd.DataFrame:
    """Geniş tablo (gün x ürün): toptan (eşik üstü kalem) hacmi; yalnızca date<=cut kalemlerinden, eşik de öyle."""
    L = lines_upto(cut)
    if thr == "fixed200":
        isb = L["qty"] >= 200
    elif thr == "p95":
        t = L.groupby("item_id")["qty"].quantile(0.95)
        isb = L["qty"] > L["item_id"].map(t)
    else:
        raise ValueError(thr)
    b = L["qty"].where(isb, 0.0).groupby([L["item_id"], L["date"]]).sum()
    return b.unstack(0)


def split_frame(d: pd.DataFrame, cut, thr: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """d: maskelenmiş df. Döner: (baz long: item_id,date,qty=base, bulk wide)."""
    bw = bulk_series(cut, thr)
    items = sorted(d["item_id"].unique())
    dates = pd.date_range(d["date"].min(), cut, freq="D")
    bw = bw.reindex(index=dates, columns=items).fillna(0.0)
    bl = bw.stack().rename("bulk").reset_index()
    bl.columns = ["date", "item_id", "bulk"]
    x = d.merge(bl, on=["date", "item_id"], how="left")
    x["qty"] = np.where(x["date"] <= cut, x["qty"] - x["bulk"].fillna(0.0), np.nan)
    assert (x.loc[x["date"] <= cut, "qty"] >= -1e-9).all(), "negatif baz"
    return x.drop(columns="bulk"), bw


# ------------------------------------------------------------------ mağaza sezon öznitelikleri
def _to_long(df: pd.DataFrame, wide: pd.DataFrame) -> np.ndarray:
    s = wide.unstack()
    idx = pd.MultiIndex.from_arrays([df["item_id"].to_numpy(), df["date"].to_numpy()])
    return s.reindex(idx).to_numpy()


def store_features(feat: pd.DataFrame) -> pd.DataFrame:
    """Mağaza baz seviyesi (28/91 gün), geçen yıl mağaza baz sezon indeksi (14/28 gün, yumuşatılmış),
    mağaza YoY büyüme, beklenen mağaza/ürün seviyesi, ürünün mağaza içi payı. Hepsi shift>=28 (LY: >=350)."""
    feat = feat.copy()
    q = feat.pivot(index="date", columns="item_id", values="qty").sort_index()
    q = q.reindex(pd.date_range(q.index.min(), q.index.max(), freq="D"))
    S = q.sum(axis=1, min_count=1)
    s28 = S.shift(28)
    st_l28 = s28.rolling(28, min_periods=14).mean()
    st_l91 = s28.rolling(91, min_periods=45).mean()
    ly14 = S.shift(357).rolling(14, min_periods=10).mean()            # t-370..t-357
    ly28 = S.shift(350).rolling(28, min_periods=20).mean()            # t-377..t-350
    lyb = S.shift(392).rolling(91, min_periods=60).mean()             # t-482..t-392 (cari 91 gün düzeyinin geçen yılı)
    sea14 = ly14 / lyb.where(lyb > 0)
    sea28 = ly28 / lyb.where(lyb > 0)
    yoy = st_l91 / lyb.where(lyb > 0)
    st_exp = st_l91 * sea28
    qs = q.shift(28)
    sh91 = qs.rolling(91, min_periods=45).sum().div(s28.rolling(91, min_periods=45).sum().where(lambda x: x > 0), axis=0)
    sh28 = qs.rolling(28, min_periods=14).sum().div(s28.rolling(28, min_periods=14).sum().where(lambda x: x > 0), axis=0)
    new = {}
    for name, ser in (("st_l28", st_l28), ("st_l91", st_l91), ("st_sea14", sea14), ("st_sea28", sea28),
                      ("st_yoy", yoy), ("st_exp", st_exp)):
        new[name] = ser.reindex(feat["date"]).to_numpy()
    new["item_share91"] = _to_long(feat, sh91)
    new["item_share28"] = _to_long(feat, sh28)
    new["item_exp"] = new["st_exp"] * new["item_share91"]
    for k, v in new.items():
        feat[k] = v
    return feat


# ------------------------------------------------------------------ BAZ
def _lgb_params(c: dict) -> dict:
    p = dict(CFG["models"]["lightgbm"])
    p.pop("tweedie_variance_power", None)
    p["n_jobs"] = 1
    if c["objective"] == "poisson":
        p["objective"] = "poisson"
    else:
        p["objective"] = "tweedie"
        p["tweedie_variance_power"] = c["tw_power"]
    p.update(c["lgb"])
    return p


def _key(c: dict, cut, tag: str) -> str:
    keys = ("thr", "objective", "tw_power", "clip_q", "half_life", "feats", "seeds", "lgb", "offset", "off_eps", "only", "drop") if tag == "base" else \
           ("thr", "objective", "tw_power", "half_life", "feats", "seeds", "lgb", "offset", "off_eps", "only", "drop")
    s = json.dumps({k: c[k] for k in keys}, sort_keys=True, default=str) + str(pd.Timestamp(cut).date()) + tag
    return hashlib.md5(s.encode()).hexdigest()[:16]


def _fit_predict(feat: pd.DataFrame, cut, horizon, c: dict) -> pd.DataFrame:
    cols = feature_columns(feat)
    if c["feats"] == "basic":
        cols = [x for x in cols if not (x.startswith("st_") or x.startswith("item_share") or x == "item_exp")]
    if c["only"]:
        cols = [x for x in cols if x in set(c["only"])]
    cols = [x for x in cols if x not in set(c["drop"])]
    train = train_matrix(feat, cut)
    test = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=horizon))]
    y = clip_target(train, c["clip_q"])
    w = time_weights(train["date"], c["half_life"])
    if c["offset"]:
        from lightgbm import LGBMRegressor
        eps = c["off_eps"]
        o_tr = np.log(train[c["offset"]].fillna(0).to_numpy() + eps)
        o_te = np.log(test[c["offset"]].fillna(0).to_numpy() + eps)
        raws = []
        for sd in c["seeds"]:
            m = LGBMRegressor(random_state=sd, **_lgb_params(c))
            m.fit(train[cols], y, sample_weight=w, init_score=o_tr)
            raws.append(m.predict(test[cols], raw_score=True))
        pred = np.exp(np.mean(raws, axis=0) + o_te) * test["is_open"].to_numpy()
    else:
        m = SeedBag("lightgbm", _lgb_params(c), c["seeds"])
        m.fit(train[cols], y, sample_weight=w)
        pred = np.clip(m.predict(test[cols]), 0, None) * test["is_open"].to_numpy()
    return pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values, "pred": pred})


def base_raw(df, cut, horizon, c: dict) -> pd.DataFrame:
    """Baz tahmini (kalibrasyonsuz); disk önbelleği (kesim + yapılandırma anahtarı)."""
    cut = pd.Timestamp(cut)
    f = CACHE / f"base_{_key(c, cut, 'base')}.pkl"
    if USE_CACHE and f.exists():
        return pickle.load(open(f, "rb"))
    d = _mask(df, cut)
    x, _ = split_frame(d, cut, c["thr"])
    feat = make_feat(x)
    if c["feats"] == "store":
        feat = store_features(feat)
    out = _fit_predict(feat, cut, horizon, c)
    if USE_CACHE:
        pickle.dump(out, open(f, "wb"))
    return out


def base_mix(df, cut, horizon, c: dict) -> pd.DataFrame:
    """LightGBM baz tahmini (+ isteğe bağlı ortalama-düzeyi harmanı). Kalibrasyonsuz."""
    b = base_raw(df, cut, horizon, c)
    if not c["ma_beta"]:
        return b
    cut = pd.Timestamp(cut)
    d = _mask(df, cut)
    x, _ = split_frame(d, cut, c["thr"])
    h = x[(x["date"] <= cut) & (x["is_open"] == 1)].sort_values("date")
    lvl = h.groupby("item_id")["qty"].apply(lambda s_: s_.tail(int(c["ma_w"])).mean())
    fo = d[(d["date"] > cut) & (d["date"] <= cut + pd.Timedelta(days=horizon))][["item_id", "date", "is_open"]]
    m = b.merge(fo, on=["item_id", "date"])
    m["pred"] = ((1 - c["ma_beta"]) * m["pred"] + c["ma_beta"] * m["item_id"].map(lvl).fillna(0.0)) * m["is_open"]
    return m[["item_id", "date", "pred"]]


# ------------------------------------------------------------------ TOPTAN
def _open_by_date(d: pd.DataFrame) -> pd.Series:
    return d.groupby("date")["is_open"].max()


def _store_season_mult(d: pd.DataFrame, cut, fut_dates: pd.DatetimeIndex, win_days: int, thr: str) -> pd.Series:
    """Tarih başına mağaza baz sezon çarpanı: geçen yıl hedef gün ±7 ortalaması / geçen yıl tahmin penceresi
    ortalaması (pencere = son win_days gün, 364 gün önce). Yoksa 1. Yalnızca <=cut verisi."""
    x, _ = split_frame(d, cut, thr)
    S = x[x["date"] <= cut].groupby("date")["qty"].sum()
    S = S.reindex(pd.date_range(S.index.min(), cut, freq="D"))
    ly_win = S.loc[cut - pd.Timedelta(days=364 + win_days - 1): cut - pd.Timedelta(days=364)]
    out = {}
    base = ly_win.mean() if ly_win.notna().sum() >= 0.8 * win_days else np.nan
    for t in fut_dates:
        seg = S.loc[t - pd.Timedelta(days=371): t - pd.Timedelta(days=357)]
        out[t] = seg.mean() / base if (seg.notna().sum() >= 10 and base and base > 0) else 1.0
    return pd.Series(out).clip(0.7, 1.6)


def bulk_expect(df, cut, horizon, c: dict) -> pd.DataFrame:
    """Beklenen günlük toptan hacmi = büzülmüş ürün ortalaması (son W açık gün) × is_open × sezon^γ."""
    cut = pd.Timestamp(cut)
    d = _mask(df, cut)
    if c["bulk_mode"] == "lgbm":
        return _bulk_lgbm(df, cut, horizon, c)
    bw = bulk_series(cut, c["thr"])
    op = _open_by_date(d)
    hist_open = op[op.index <= cut]
    hist_open = hist_open[hist_open > 0]
    W = int(c["bulk_w"])
    days = hist_open.index[-W:]
    items = sorted(d["item_id"].unique())
    bw = bw.reindex(index=days, columns=items).fillna(0.0)
    per_day = bw.sum(axis=0) / len(days)                       # ürün başına açık gün başına toptan
    est = (1 - c["bulk_s"]) * per_day + c["bulk_s"] * per_day.mean()
    fut = d[(d["date"] > cut) & (d["date"] <= cut + pd.Timedelta(days=horizon))][["item_id", "date", "is_open"]].copy()
    mult = np.ones(len(fut))
    if c["bulk_season"]:
        sm = _store_season_mult(d, cut, pd.DatetimeIndex(sorted(fut["date"].unique())), 91, c["thr"])
        mult = fut["date"].map(sm).fillna(1.0).to_numpy() ** c["bulk_season"]
    fut["pred"] = fut["item_id"].map(est).fillna(0.0).to_numpy() * fut["is_open"].to_numpy() * mult
    return fut[["item_id", "date", "pred"]].reset_index(drop=True)


def _bulk_lgbm(df, cut, horizon, c) -> pd.DataFrame:
    f = CACHE / f"bulk_{_key(c, cut, 'bulk')}.pkl"
    if USE_CACHE and f.exists():
        return pickle.load(open(f, "rb"))
    d = _mask(df, cut)
    x, bw = split_frame(d, cut, c["thr"])
    bl = bw.stack().rename("bq").reset_index()
    bl.columns = ["date", "item_id", "bq"]
    y = d.merge(bl, on=["date", "item_id"], how="left")
    y["qty"] = np.where(y["date"] <= cut, y["bq"], np.nan)
    feat = make_feat(y.drop(columns="bq"))
    if c["feats"] == "store":
        feat = store_features(feat)
    cc = dict(c, clip_q=None)
    out = _fit_predict(feat, cut, horizon, cc)
    if USE_CACHE:
        pickle.dump(out, open(f, "wb"))
    return out


# ------------------------------------------------------------------ kalibrasyon
def calib_factor(df, cut, horizon, c: dict) -> float:
    """Son k kesimde (cut-28j, j=1..k; pencere (cut-28j, cut-28j+28] <= cut) baz gerçek/tahmin oranı."""
    k = int(c["calib_k"])
    if k <= 0:
        return 1.0
    cut = pd.Timestamp(cut)
    d = _mask(df, cut)
    x, _ = split_frame(d, cut, c["thr"])                      # baz gerçeği (eşik cut'tan)
    num = den = 0.0
    for j in range(1, k + 1):
        cj = cut - pd.Timedelta(days=28 * j)
        if cj < d["date"].min() + pd.Timedelta(days=150):
            continue
        p = base_mix(df, cj, horizon, c)
        a = x[(x["date"] > cj) & (x["date"] <= cj + pd.Timedelta(days=28))][["item_id", "date", "qty"]]
        assert a["date"].max() <= cut
        m = a.merge(p, on=["item_id", "date"])
        num += m["qty"].sum()
        den += m["pred"].sum()
    if den <= 0 or num <= 0:
        return 1.0
    r = num / den
    return float(np.clip(1 + c["calib_a"] * (r - 1), 0.5, 2.0))


# ------------------------------------------------------------------ birleşik
def components(df, cut, horizon, c: dict) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    b = base_mix(df, cut, horizon, c)
    bu = bulk_expect(df, cut, horizon, c)
    return b, bu, calib_factor(df, cut, horizon, c)


def combine(b: pd.DataFrame, bu: pd.DataFrame, r: float, lam: float) -> pd.DataFrame:
    m = b.merge(bu.rename(columns={"pred": "bulk"}), on=["item_id", "date"])
    m["pred"] = m["pred"] * r + lam * m["bulk"]
    return m[["item_id", "date", "pred"]]


def make_predict(**kw):
    c = {**DEFAULT, **kw}

    def fn(df, cut, horizon):
        b, bu, r = components(df, cut, horizon, c)
        return combine(b, bu, r, c["lam"])
    fn.cfg = c
    return fn


# Seçilen varyant (SONUC.md'de belirlenir)
SELECTED = dict(
    DEFAULT,
    thr="fixed200", objective="poisson", feats="store", half_life=90, seeds=(42, 1, 2),
    lgb=dict(num_leaves=15, min_child_samples=100, n_estimators=600, learning_rate=0.03, colsample_bytree=0.5, reg_lambda=10.0),
    ma_beta=0.5, ma_w=28,                       # baz = 0.5 LightGBM + 0.5 son 28 açık gün baz ortalaması
    bulk_mode="shrunk", bulk_w=60, bulk_s=0.3, bulk_season=0.0, lam=1.25,
    calib_k=0,
)


def predict(df, cut, horizon, **kw) -> pd.DataFrame:
    c = {**SELECTED, **kw}
    b, bu, r = components(df, cut, horizon, c)
    return combine(b, bu, r, c["lam"])


def predict_base(df, cut, horizon, **kw) -> pd.DataFrame:
    c = {**SELECTED, **kw}
    b = base_mix(df, cut, horizon, c)
    r = calib_factor(df, cut, horizon, c)
    return b.assign(pred=b["pred"] * r)


def predict_bulk(df, cut, horizon, **kw) -> pd.DataFrame:
    c = {**SELECTED, **kw}
    bu = bulk_expect(df, cut, horizon, c)
    return bu   # beklenen toptan hacmi (lam uygulanmamış): predict = predict_base + lam * predict_bulk
