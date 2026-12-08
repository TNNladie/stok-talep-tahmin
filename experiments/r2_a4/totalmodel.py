"""Doğrudan 28 günlük toplam modeli (ürün × kesim). Sızıntı: eğitim örneği c' için hedef (c', c'+28] ve
c'+28 <= cut olmalı; öznitelikler yalnızca <= c' verisini kullanır."""
from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb

H = 28


def _wide(df):
    q = df.pivot(index="date", columns="item_id", values="qty").sort_index()
    o = df.pivot(index="date", columns="item_id", values="is_open").sort_index().fillna(1)
    return q, o


def build_samples(df, cuts, with_target=True):
    """df: qty'si cut sonrası NaN olabilir. cuts: Timestamp listesi. Her (item, cut) için satır."""
    q, o = _wide(df)
    store = q.sum(axis=1, min_count=1)
    rows = []
    idx = q.index
    for c in cuts:
        h = q.loc[:c]
        ho = o.loc[:c]
        if len(h) < 91:
            continue
        w28, w91, w56 = h.iloc[-28:], h.iloc[-91:], h.iloc[-56:-28]
        o28, o91 = ho.iloc[-28:], ho.iloc[-91:]
        fut_idx = pd.date_range(c + pd.Timedelta(days=1), periods=H)
        fo = o.reindex(fut_idx)
        n_open_t = fo.sum()  # takvim bilinir kabul (harness is_open gelecekte verir)
        # geçen yıl aynı pencere
        yoy_idx = fut_idx - pd.Timedelta(days=364)
        yq = q.reindex(yoy_idx)
        yoy = yq.sum() if yq.notna().all().all() else yq.sum() * np.nan
        yoy_prev_idx = pd.date_range(c - pd.Timedelta(days=27), periods=H) - pd.Timedelta(days=364)
        yp = q.reindex(yoy_prev_idx)
        yoy_prev = yp.sum() if yp.notna().all().all() else yp.sum() * np.nan
        # açık gün başına ortalama/medyan
        def per_open(win, ow, f):
            m = win.where(ow == 1)
            return getattr(m, f)()
        mean28o = per_open(w28, o28, "mean"); med28o = per_open(w28, o28, "median")
        mean91o = per_open(w91, o91, "mean"); med91o = per_open(w91, o91, "median")
        mean56o = per_open(w56, ho.iloc[-56:-28], "mean")
        longm = h.where(ho == 1).mean()
        base = (mean91o.clip(lower=1e-3) * n_open_t)
        d = pd.DataFrame({
            "item_id": q.columns, "cut": c,
            "base": base.values,
            "r_mean28": (mean28o * n_open_t / base).values,
            "r_med28": (med28o * n_open_t / base).values,
            "r_mean56p": (mean56o * n_open_t / base).values,
            "r_med91": (med91o * n_open_t / base).values,
            "r_long": (longm * n_open_t / base).values,
            "r_yoy": (yoy.values / base.values),
            "r_yoy_prev": (yoy_prev.values / base.values),
            "cv91": (w91.where(o91 == 1).std() / mean91o.clip(lower=1e-3)).values,
            "nz28": ((w28 > 0).sum() / o28.sum().clip(lower=1)).values,
            "n_open_t": n_open_t.values,
            "month": c.month, "woy": c.isocalendar()[1],
            "store_r": float(store.loc[:c].iloc[-28:].sum() / max(store.loc[:c].iloc[-91:].sum() / 91 * 28, 1e-3)),
        })
        if with_target:
            t = q.reindex(fut_idx)
            d["T"] = t.sum(min_count=H).values
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


FEATS = ["r_mean28", "r_med28", "r_mean56p", "r_med91", "r_long", "r_yoy", "r_yoy_prev", "cv91", "nz28", "store_r"]

DEFAULT = dict(num_leaves=6, learning_rate=0.03, n_estimators=250, min_child_samples=40, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=1,
               objective="regression")


def fit_total(df, cut, params=None, half_life=180, clip_ratio=4.0, seeds=(0,)):
    """cut'a kadar bilinen veriyle toplam modeli eğitir; (model_list, predict_fn) döner."""
    p = dict(DEFAULT); p.update(params or {})
    # eğitim kesimleri: cut ile aynı haftanın günü, hedef penceresi c'+28 <= cut
    cands = [cut - pd.Timedelta(days=H + 7 * k) for k in range(200)][::-1]
    cands = [c for c in cands if c >= df["date"].min() + pd.Timedelta(days=91)]
    S = build_samples(df, cands, with_target=True)
    S = S.dropna(subset=["T"])
    S = S[S["base"] > 0.01]
    S["y"] = (S["T"] / S["base"]).clip(upper=clip_ratio)
    age = (cut - S["cut"]).dt.days.to_numpy()
    w = 0.5 ** (age / half_life) if half_life else None
    assert (S["cut"] + pd.Timedelta(days=H) <= cut).all(), "sızıntı"
    models = []
    for s in seeds:
        m = lgb.LGBMRegressor(random_state=s, **p)
        m.fit(S[FEATS], S["y"], sample_weight=w)
        models.append(m)
    return models


def predict_total_sum(models, df, cut):
    """Ürün başına 28 günlük toplam tahmini (Series, item_id indeksli)."""
    S = build_samples(df, [cut], with_target=False)
    r = np.mean([m.predict(S[FEATS]) for m in models], axis=0)
    return pd.Series(np.clip(r, 0, None) * S["base"].to_numpy(), index=S["item_id"].to_numpy())
