"""Tur 3 / l3: ortalama-yansız aşağıdan-yukarı model — mağaza sezon öznitelikleri + veri artırma.

Özniteliklerin hepsi (hedef gün t, sanal kesim c' = t - hh) çiftine göre hesaplanır:
  * "kesim anına sabit" tablolar T(c') -> tablo.shift(hh) (c' ve öncesi veri),
  * "geçen yıl" tabloları t-364 civarı pencereler (t-354 <= c' olduğundan kesim öncesi).
Gerçek tahminde c' = kesim, hh = t - kesim (1..28). Eğitimde hh ∈ train_hh (örn. (28,) ya da (7,14,21,28)).
Kesimden sonraki qty her zaman NaN'a maskelenir (hem 50 ürünlük df'de hem top150/300 tablolarında).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import warnings; warnings.filterwarnings("ignore")
import lightgbm as lgb  # noqa: E402

try:
    import holidays
    _UK = holidays.UK(years=range(2009, 2031))
except Exception:  # pragma: no cover
    _UK = {}

H = 28
TABLE_DIR = ROOT / "experiments" / "r2_a3"
_TABLES: dict[int, pd.DataFrame] = {}


def load_table(N: int) -> pd.DataFrame:
    """top-N günlük tablo (ham; maskeleme build_panel'de). Sızıntı testi bu fonksiyonu değiştirir."""
    if N not in _TABLES:
        _TABLES[N] = pd.read_parquet(TABLE_DIR / f"daily_top{N}.parquet")
    return _TABLES[N]


# ------------------------------------------------------------------------------ panel
class Panel:
    pass


def build_panel(tbl: pd.DataFrame, cut: pd.Timestamp, horizon: int = H, fclip: float | None = None) -> Panel:
    cut = pd.Timestamp(cut)
    d = tbl[tbl["date"] <= cut + pd.Timedelta(days=horizon)]
    q = d.pivot(index="date", columns="item_id", values="qty")
    dates = pd.date_range(q.index.min(), q.index.max(), freq="D")
    q = q.reindex(dates)
    op = d.groupby("date")["is_open"].first().reindex(dates).fillna(0).to_numpy().astype(bool)
    q.loc[q.index > cut] = np.nan                                    # SIZINTI KORUMASI: kesim sonrası qty yok
    qo = q.where(pd.Series(op, index=dates), np.nan, axis=0)         # yalnız açık günler
    P = Panel()
    P.cut, P.dates, P.items, P.open = cut, dates, list(q.columns), op
    P.cpos = int(dates.get_loc(cut))
    P.T, P.I = qo.shape
    P.Qo = qo.to_numpy(float)                                        # hedef (kırpılmamış)
    if fclip:                                                        # öznitelikler için toptan sıçrama kırpması (yalnız <= kesim verisinden)
        cap = qo.quantile(fclip)
        qo = qo.clip(upper=cap, axis=1)
    P.Qf = qo.to_numpy(float)
    f = lambda df: df.to_numpy(float)  # noqa: E731
    P.m7 = f(qo.rolling(7, min_periods=1).mean())
    P.m28 = f(qo.rolling(28, min_periods=3).mean())
    P.m91 = f(qo.rolling(91, min_periods=7).mean())
    P.ewm28 = f(qo.ewm(span=28, min_periods=1, ignore_na=True).mean())
    P.nz28 = f((qo > 0).astype(float).where(qo.notna(), np.nan).rolling(28, min_periods=3).mean())
    P.sd28 = f(qo.rolling(28, min_periods=5).std())
    P.med28 = f(qo.rolling(28, min_periods=3).median())
    P.ily = f(qo.rolling(28, min_periods=7).mean().shift(351))       # geçen yıl hedef penceresi (t-378..t-351)
    # mağaza (tablodaki tüm ürünler) günlük toplam, yalnız açık gün
    s = qo.sum(axis=1, min_count=1)
    P.s = s.to_numpy(float)
    P.sm28 = s.rolling(28, min_periods=10).mean().to_numpy(float)
    P.sm91 = s.rolling(91, min_periods=30).mean().to_numpy(float)
    P.ls21 = s.rolling(21, min_periods=10).mean().shift(354).to_numpy(float)   # t-374..t-354 (t-364 merkezli)
    P.sm_ly_nonce = None
    # takvim
    P.dow = dates.dayofweek.to_numpy()
    P.woy = dates.isocalendar().week.to_numpy().astype(int)
    P.hol = np.array([int(x in _UK) for x in dates.date])
    P.doy = dates.dayofyear.to_numpy()
    return P


def _g(tab, ti):
    """tab (T,) ya da (T,I) için ti (n,) / (ii) ile güvenli gather; negatif konum -> NaN."""
    ti = np.asarray(ti)
    ok = ti >= 0
    return ok, np.where(ok, ti, 0)


def feat_rows(P: Panel, ti: np.ndarray, ii: np.ndarray, hh: np.ndarray, store: bool = True) -> pd.DataFrame:
    """Hedef (ti, ii) için, sanal kesim c' = ti - hh'a göre öznitelik matrisi."""
    ci = ti - hh                                              # kesim konumu
    out: dict[str, np.ndarray] = {}

    def item(tab, pos):
        ok, p = _g(tab, pos)
        return np.where(ok, tab[p, ii], np.nan)

    def vec(tab, pos):
        ok, p = _g(tab, pos)
        return np.where(ok, tab[p], np.nan)

    for nm in ("m7", "m28", "m91", "ewm28", "nz28", "sd28", "med28"):
        out[nm] = item(getattr(P, nm), ci)
    k = np.ceil(hh / 7).astype(int)                           # c' veya öncesindeki son aynı-hafta-günü
    l1, l2, l3, l4 = (item(P.Qf, ti - 7 * (k + j)) for j in range(4))
    out["lag1"], out["lag2"] = l1, l2
    with np.errstate(all="ignore"):
        out["dow_mean4"] = np.nanmean(np.stack([l1, l2, l3, l4]), axis=0)
    out["hh"] = hh.astype(float)
    out["dow"] = P.dow[ti].astype(float)
    out["woy"] = P.woy[ti].astype(float)
    out["hol"] = P.hol[ti].astype(float)
    # ürün düzeyi geçen yıl (kesimden >= 354 gün önce): sezon bilgisi ürün başına
    ily = item(P.ily, ti)
    base = item(P.m28, ci - 364)
    out["ily"] = ily
    out["ily_rel"] = (ily + 1.0) / (base + 1.0)
    if store:
        sm28, sm91 = vec(P.sm28, ci), vec(P.sm91, ci)
        sm91_ly, sm28_ly = vec(P.sm91, ci - 364), vec(P.sm28, ci - 364)
        ls = vec(P.ls21, ti)
        with np.errstate(all="ignore"):
            out["st_m28"], out["st_m91"] = sm28, sm91
            out["st_yoy"] = sm91 / sm91_ly                                   # mağaza yoy büyüme (son 91g / geçen yıl 91g)
            out["st_ly91"] = ls / sm91_ly                                    # hedef haftanın geçen yıl mağaza indeks oranı
            out["st_ly28"] = ls / sm28_ly
            out["share91"] = out["m91"] / sm91                               # ürünün mağaza payı
            out["proj_season"] = out["m91"] * out["st_ly91"]                 # seviye × geçen yıl sezon oranı
            out["proj_season28"] = out["m28"] * out["st_ly28"]
            out["proj_yoy"] = ily * out["st_yoy"]                            # geçen yıl hedef dönemi × yoy büyüme
    return pd.DataFrame(out).astype("float32")


# ------------------------------------------------------------------------------ eğitim/tahmin
BASE = dict(N=50, w50=1.0, train_hh=(28,), pred="fixed28", store=True, objective="poisson", tw=1.2, clip=None,
            half_life=180, n_est=400, lr=0.04, leaves=31, mcs=50, col=0.7, seed=42, model="lgb",
            boot=0, boot_seed=0, fclip=None)


def _lgb(cfg):
    p = dict(n_estimators=cfg["n_est"], learning_rate=cfg["lr"], num_leaves=cfg["leaves"], min_child_samples=cfg["mcs"],
             subsample=0.8, subsample_freq=1, colsample_bytree=cfg["col"], reg_lambda=5.0, verbose=-1, n_jobs=1,
             random_state=cfg["seed"], objective=cfg["objective"])
    if cfg["objective"] == "tweedie":
        p["tweedie_variance_power"] = cfg["tw"]
    return lgb.LGBMRegressor(**p)


def train_set(P: Panel, cfg, eval_items):
    """Eğitim satırları: hedef t <= kesim, sanal kesim c' = t - hh."""
    ii_eval = np.array([P.items.index(i) for i in eval_items]) if False else None  # noqa: F841
    cp = P.cpos
    t_all = np.arange(P.T)
    parts_X, parts_y, parts_w, parts_t, parts_i = [], [], [], [], []
    isin_eval = np.isin(np.array(P.items), np.array(list(eval_items)))
    for hh in cfg["train_hh"]:
        tt = t_all[(t_all <= cp) & (t_all - hh >= 28) & P.open[:P.T]]
        T_, I_ = np.meshgrid(tt, np.arange(P.I), indexing="ij")
        T_, I_ = T_.ravel(), I_.ravel()
        y = P.Qo[T_, I_]
        ok = ~np.isnan(y)
        T_, I_, y = T_[ok], I_[ok], y[ok]
        X = feat_rows(P, T_, I_, np.full(len(T_), hh), cfg["store"])
        parts_X.append(X)
        parts_y.append(y)
        parts_t.append(T_)
        parts_i.append(I_)
    X = pd.concat(parts_X, ignore_index=True)
    y = np.concatenate(parts_y)
    t = np.concatenate(parts_t)
    i = np.concatenate(parts_i)
    w = 0.5 ** ((cp - t) / cfg["half_life"]) if cfg["half_life"] else np.ones(len(t))
    w = w * np.where(isin_eval[i], cfg["w50"], 1.0)
    if cfg["clip"]:
        cap = pd.Series(y).groupby(i).transform(lambda s: s.quantile(cfg["clip"])).to_numpy()
        y = np.minimum(y, cap)
    return X, y, w, t, i


def fit_predict(df: pd.DataFrame, cut, horizon: int, cfg: dict) -> pd.DataFrame:
    """Döner: item_id, date, pred (df'deki 50 ürün, kesim+1..kesim+horizon; kapalı gün 0)."""
    cfg = {**BASE, **cfg}
    cut = pd.Timestamp(cut)
    eval_items = list(pd.unique(df["item_id"]))
    tbl = df if cfg["N"] == 50 else load_table(cfg["N"])
    P = build_panel(tbl, cut, horizon, cfg["fclip"])
    X, y, w, t, i = train_set(P, cfg, eval_items)
    cp = P.cpos
    # tahmin satırları
    fut_t = np.arange(cp + 1, cp + horizon + 1)
    ii_eval = np.array([P.items.index(it) for it in eval_items])
    T_, I_ = np.meshgrid(fut_t, ii_eval, indexing="ij")
    T_, I_ = T_.ravel(), I_.ravel()
    hh = (T_ - cp) if cfg["pred"] == "real" else np.full(len(T_), 28)
    Xt = feat_rows(P, T_, I_, hh, cfg["store"])
    preds = []
    nb = max(cfg["boot"], 1)
    for b in range(nb):
        wb = w
        if cfg["boot"]:                                       # haftalık blok bootstrap (takvim haftası, tüm ürünler aynı blok)
            rng = np.random.default_rng(cfg["boot_seed"] * 100 + b)
            blk = (cp - t) // 7
            cnt = rng.poisson(1.0, blk.max() + 1)
            wb = w * cnt[blk]
        c2 = {**cfg, "seed": cfg["seed"] + b}
        if cfg["model"] == "rf":
            from sklearn.ensemble import RandomForestRegressor
            m = RandomForestRegressor(n_estimators=150, max_features=0.33, min_samples_leaf=20, n_jobs=1, random_state=c2["seed"])
            m.fit(X.fillna(-1), y, sample_weight=wb)
            preds.append(m.predict(Xt.fillna(-1)))
        else:
            m = _lgb(c2)
            m.fit(X, y, sample_weight=wb)
            preds.append(m.predict(Xt))
    p = np.clip(np.mean(preds, axis=0), 0, None)
    isopen = P.open[T_]
    out = pd.DataFrame({"item_id": np.array(P.items, dtype=object)[I_], "date": P.dates[T_], "pred": p * isopen,
                        "med28": P.med28[cp, I_] * isopen})
    out["item_id"] = out["item_id"].astype(df["item_id"].dtype)
    # df'deki (kapalı gün dahil) tüm gelecek satırları kapsa
    fut = df[(df["date"] > cut) & (df["date"] <= cut + pd.Timedelta(days=horizon))][["item_id", "date"]]
    out = fut.merge(out, on=["item_id", "date"], how="left")
    out["pred"] = out["pred"].fillna(0.0)
    out["med28"] = out["med28"].fillna(0.0)
    return out


_CACHE: dict = {}


def cached_fit_predict(df, cut, horizon, cfg):
    cfg = {**BASE, **cfg}
    key = (tuple(sorted(cfg.items(), key=lambda kv: kv[0])), pd.Timestamp(cut), len(df),
           float(df.loc[df["date"] <= cut, "qty"].sum()))
    if key not in _CACHE:
        _CACHE[key] = fit_predict(df, cut, horizon, cfg)
    return _CACHE[key]


def calib_factor(df, cut, horizon, cfg, k_back=2, lam=1.0, lo=0.7, hi=1.6):
    """Yalnızca kesimden ÖNCE biten pencereler: kesim c-28j için eğitip (c-28j, c-28(j-1)] gerçeğiyle karşılaştır.
    Döner: katsayı (Σ gerçek / Σ tahmin, büzülmüş ve kırpılmış)."""
    cut = pd.Timestamp(cut)
    ys, ps = 0.0, 0.0
    for j in range(1, k_back + 1):
        c0 = cut - pd.Timedelta(days=horizon * j)
        # c0 sonrası qty'yi df'te kesime kadar bildiğimiz için gerçek: pencere (c0, c0+28] <= cut
        hist = df[df["date"] <= cut]
        sub = pd.concat([hist[hist["date"] <= c0],
                         hist[hist["date"] > c0].assign(qty=np.nan, price=np.nan)], ignore_index=True)
        sub = sub[sub["date"] <= c0 + pd.Timedelta(days=horizon)]
        pr = cached_fit_predict(sub, c0, horizon, cfg)
        act = hist[(hist["date"] > c0) & (hist["date"] <= c0 + pd.Timedelta(days=horizon))][["item_id", "date", "qty"]]
        m = act.merge(pr[["item_id", "date", "pred"]], on=["item_id", "date"])
        ys += float(m["qty"].sum())
        ps += float(m["pred"].sum())
    r = ys / ps if ps > 0 else 1.0
    return float(np.clip(1.0 + lam * (r - 1.0), lo, hi))
