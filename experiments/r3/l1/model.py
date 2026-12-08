"""Yukarıdan-aşağı sezonsal toplam talep modeli (L1).

1) Mağaza düzeyi (50 ürün toplamı): küçük kalem (<big_thr adet) serisinin son `win` açık gün seviyesi ×
   (hedef günlerin yıl-önü yumuşak seviyesi / son pencerenin yıl-önü seviyesi)^gamma  +  büyük kalem
   beklentisi (geçmiş açık gün ortalaması × bm). Yıl-önü verisi yoksa (Q4 2010 katları) sezon oranı = 1.
2) Ürünlere: küçük parça payı = son `swin` gün küçük kalem payı × ürün sezon çarpanı (mağaza oranına büzülmüş,
   shrink = n/(n+k)); büyük parça payı = geçmiş büyük kalem payı (bmix ile küçük paya karıştırılır).
3) Günlere: haftanın günü profili × is_open (mağaza kapalıysa 0).
Sızıntı: yalnızca <= kesim tarihli kalem/gün verisi kullanılır (assert).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
LINES_PATH = ROOT / "experiments" / "r2_a2" / "lines.parquet"
_LINES = None

# Seçilen varyant (SONUC.md): big_thr=500, bm=1.0, win=28, gamma=1, bmix=0.5 (LOFO ile kararlı);
# item_season=True (k=10000, isw=56) dev'de nötr; yalnızca yıl-önü verisi olan katlarda etkindir (Q4 2011 için a priori).
DEFAULT = dict(win=28, gamma=1.0, rclip=(0.6, 1.8), smooth=21, bm=1.0, bwin=365, big_thr=500,
               swin=28, k=10000.0, item_season=True, dow_win=182, item_clip=(0.4, 2.5), isw=56,
               bmix=0.5, bshare_win=10_000)


def _lines():
    global _LINES
    if _LINES is None:
        _LINES = pd.read_parquet(LINES_PATH, columns=["item_id", "date", "qty"])
    return _LINES


def _hist_lines(cut):
    L = _lines()
    L = L[L["date"] <= cut]
    assert L["date"].max() <= cut, "sızıntı: kesim sonrası kalem"
    return L


def _store_cal(df):
    return df.groupby("date")["is_open"].max()


def store_level(df: pd.DataFrame, cut, horizon: int, **kw) -> pd.DataFrame:
    """Mağaza düzeyi günlük tahmin (50 ürün toplamı): date, is_open, small, big, ratio, pred."""
    P = {**DEFAULT, **kw}
    cut = pd.Timestamp(cut)
    cal = _store_cal(df)
    fut_days = pd.date_range(cut + pd.Timedelta(days=1), periods=horizon)
    L = _hist_lines(cut)
    idx = pd.date_range(cal.index.min(), cut)
    is_small = L["qty"] < P["big_thr"]
    sm = L[is_small].groupby("date")["qty"].sum().reindex(idx).fillna(0.0)
    bg = L[~is_small].groupby("date")["qty"].sum().reindex(idx).fillna(0.0)
    op = cal.reindex(idx).fillna(0).astype(bool)
    smooth = sm.where(op).rolling(P["smooth"], center=True, min_periods=max(5, P["smooth"] // 3)).mean()
    # hedef-364 <= kesim-336 olduğundan merkezlenmiş pencere kesimi aşmaz
    sm_full = smooth.reindex(pd.date_range(idx.min(), cut + pd.Timedelta(days=horizon)))
    rec_days = idx[op.values][-P["win"]:]
    lvl = sm[rec_days].mean()
    fopen = cal.reindex(fut_days).fillna(0).astype(bool)
    den = sm_full.reindex(rec_days - pd.Timedelta(days=364))
    has = False
    ratio = pd.Series(1.0, index=fut_days)
    if len(rec_days) and not den.isna().any():
        num = sm_full.reindex(fut_days - pd.Timedelta(days=364))
        num.index = fut_days
        has = bool(num.notna().any())
        ratio = (num / den.mean()).fillna(1.0).clip(*P["rclip"])
    ratio = ratio ** P["gamma"]
    d = sm.where(op).iloc[-P["dow_win"]:]
    prof = d.groupby(d.index.dayofweek).mean().reindex(range(7)).fillna(0.0)
    prof = prof / prof[prof > 0].mean()
    dowf = pd.Series(prof.reindex(fut_days.dayofweek).to_numpy(), index=fut_days)
    small_pred = lvl * ratio * dowf * fopen
    B = bg[idx[op.values][-P["bwin"]:]].mean() * P["bm"]
    big_pred = pd.Series(B, index=fut_days) * fopen
    out = pd.DataFrame({"date": fut_days, "is_open": fopen.astype(int).to_numpy(), "small": small_pred.to_numpy(),
                        "big": big_pred.to_numpy(), "ratio": ratio.to_numpy()})
    out["pred"] = out["small"] + out["big"]
    out.attrs["has_season"] = has
    return out


def _item_shares(df, cut, P, fut_days, st):
    """(small_share[date x item], big_share[date x item]) — her satır toplamı 1."""
    L = _hist_lines(cut)
    items = sorted(df["item_id"].unique())
    is_small = L["qty"] < P["big_thr"]
    Ls, Lb = L[is_small], L[~is_small]
    base = Ls[Ls["date"] > cut - pd.Timedelta(days=P["swin"])].groupby("item_id")["qty"].sum().reindex(items).fillna(0.0)
    if base.sum() <= 0:
        base[:] = 1.0
    shares = pd.DataFrame(np.tile(base.to_numpy(), (len(fut_days), 1)), index=fut_days, columns=items)
    if P["item_season"] and st.attrs.get("has_season", False):
        idx = pd.date_range(df["date"].min(), cut)
        op = _store_cal(df).reindex(idx).fillna(0).astype(bool)
        piv = Ls.pivot_table(index="date", columns="item_id", values="qty", aggfunc="sum").reindex(idx).reindex(columns=items).fillna(0.0)
        w = P["isw"]
        full = pd.date_range(idx.min(), cut + pd.Timedelta(days=len(fut_days)))
        sm_i = piv.where(op).rolling(w, center=True, min_periods=max(5, w // 3)).mean().reindex(full)
        rec_days = idx[op.values][-P["win"]:]
        den = sm_i.reindex(rec_days - pd.Timedelta(days=364)).mean()
        num = sm_i.reindex(fut_days - pd.Timedelta(days=364))
        num.index = fut_days
        eps = 0.02
        lr = np.log(((num + eps) / (den + eps)).clip(*P["item_clip"])).to_numpy()
        lr_store = np.log(st["ratio"].clip(lower=1e-3).to_numpy())[:, None]
        yo = piv.reindex(rec_days - pd.Timedelta(days=364)).sum()
        sh = (yo / (yo + P["k"])).reindex(items).fillna(0.0).to_numpy()[None, :]
        mix = np.where(np.isnan(lr), lr_store, lr_store + sh * (lr - lr_store))
        shares = shares * np.exp(mix - lr_store)
    shares = shares.div(shares.sum(axis=1), axis=0)
    Lb = Lb[Lb["date"] > cut - pd.Timedelta(days=P["bshare_win"])]
    big = Lb.groupby("item_id")["qty"].sum().reindex(items).fillna(0.0)
    bs = (big / big.sum()) if big.sum() > 0 else pd.Series(1 / len(items), index=items)
    bshare = P["bmix"] * bs.to_numpy()[None, :] + (1 - P["bmix"]) * shares.to_numpy()
    bshare = pd.DataFrame(np.broadcast_to(bshare, shares.shape), index=fut_days, columns=items)
    return shares, bshare


def predict(df: pd.DataFrame, cut, horizon: int, **kw) -> pd.DataFrame:
    """predict_fn(df, cut, horizon) -> DataFrame[item_id, date, pred] (harness_v2 ile uyumlu)."""
    P = {**DEFAULT, **kw}
    cut = pd.Timestamp(cut)
    st = store_level(df, cut, horizon, **kw)
    fut_days = pd.DatetimeIndex(st["date"])
    shares, bshare = _item_shares(df, cut, P, fut_days, st)
    items = list(shares.columns)
    mat = pd.DataFrame(st["small"].to_numpy()[:, None] * shares.to_numpy() + st["big"].to_numpy()[:, None] * bshare.to_numpy(),
                       index=fut_days, columns=items)
    long = mat.stack().rename("pred").reset_index()
    long.columns = ["date", "item_id", "pred"]
    long = long.merge(df[["item_id", "date", "is_open"]], on=["item_id", "date"], how="left")
    long["pred"] = long["pred"] * long["is_open"].fillna(0)
    return long[["item_id", "date", "pred"]]
