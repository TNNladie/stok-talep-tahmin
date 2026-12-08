"""Öznitelik laboratuvarı — aday öznitelik grupları (ajan A).

Tüm gruplar add_features çıktısı üzerine sütun ekler. Kural: t günü için yalnızca
t-horizon (28) ve öncesi qty kullanılır. Veri tam panel (her ürün x her gün) olduğu için
hesaplar geniş (tarih x ürün) matriste vektörel yapılır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="date", columns="item_id", values=col).sort_index()


def _put(df: pd.DataFrame, name: str, wide: pd.DataFrame) -> None:
    s = wide.unstack()  # index (item_id, date)
    idx = pd.MultiIndex.from_arrays([df["item_id"].to_numpy(), df["date"].to_numpy()])
    df[name] = s.reindex(idx).to_numpy()


def _div(a, b):
    b = b.where(b != 0) if hasattr(b, "where") else b
    return a / b


def add_groups(df: pd.DataFrame, groups: list[str], horizon: int = 28) -> pd.DataFrame:
    df = df.copy()
    H = horizon
    q = _wide(df, "qty")
    op = _wide(df, "is_open").fillna(1)
    sq = q.shift(H)                      # t-28'deki qty (geleceğe ait NaN'lar zaten yok: kayma >= ufuk)
    so = op.shift(H)
    sq_open = sq.where(so == 1)          # yalnızca açık günler (kapalı gün 0 sayılmaz)
    dow = pd.Series(q.index.dayofweek, index=q.index)

    if "ewm" in groups:
        for sp in (7, 28, 91):
            _put(df, f"ewm_{sp}", sq.ewm(span=sp, min_periods=1).mean())
    if "ewm_open" in groups:
        for sp in (7, 28, 91):
            _put(df, f"ewmo_{sp}", sq_open.ewm(span=sp, min_periods=1, ignore_na=True).mean())

    if "dist" in groups:
        _put(df, "roll_med_28", sq.rolling(28, min_periods=1).median())
        r91 = sq.rolling(91, min_periods=7)
        _put(df, "roll_q25_91", r91.quantile(0.25))
        _put(df, "roll_q75_91", r91.quantile(0.75))
        _put(df, "roll_q90_91", r91.quantile(0.90))
        _put(df, "roll_max_28", sq.rolling(28, min_periods=1).max())
        _put(df, "roll_max_91", r91.max())
        nzc = (sq > 0).astype(float).where(sq.notna()).rolling(91, min_periods=7).sum()
        _put(df, "nz_mean_91", _div(sq.rolling(91, min_periods=7).sum(), nzc))
        _put(df, "cv_91", _div(r91.std(), r91.mean()))
    if "dist_small" in groups:   # dağılım grubunun küçük alt kümesi
        _put(df, "roll_med_28", sq.rolling(28, min_periods=1).median())
        nzc = (sq > 0).astype(float).where(sq.notna()).rolling(91, min_periods=7).sum()
        _put(df, "nz_mean_91", _div(sq.rolling(91, min_periods=7).sum(), nzc))

    if "recency" in groups:
        sold = (sq > 0)
        pos = pd.DataFrame(np.arange(len(sq))[:, None].repeat(sq.shape[1], 1), index=sq.index, columns=sq.columns)
        last = pos.where(sold).ffill()
        _put(df, "days_since_sale", pos - last + H)     # gerçek t'den bakıldığında geçen gün
        _put(df, "nz_days_91", sold.astype(float).where(sq.notna()).rolling(91, min_periods=7).sum())

    if "dowprof" in groups or "dowprof_store" in groups:
        # ürün x haftanın günü: t-28, t-35, ... (aynı gün) genişleyen ortalama / ürün genel genişleyen ortalama
        cs_all = sq_open.fillna(0).cumsum()
        cn_all = sq_open.notna().cumsum()
        mean_all = _div(cs_all, cn_all)
        dmean = sq_open.groupby(dow.values).transform(lambda x: x.expanding(min_periods=4).mean())
        if "dowprof" in groups:
            _put(df, "item_dow_ratio", _div(dmean, mean_all))
        if "dowprof_store" in groups:
            st = sq_open.sum(axis=1, min_count=1)
            st_d = st.groupby(dow.values).transform(lambda x: x.expanding(min_periods=4).mean())
            st_all = st.expanding(min_periods=4).mean()
            ratio = _div(st_d, st_all)
            _put(df, "store_dow_ratio", pd.DataFrame({c: ratio for c in q.columns}))

    if "lags_extra" in groups:
        for L in (49, 63, 91, 182, 364):
            _put(df, f"xlag_{L}", q.shift(L))
    if "yoy" in groups:
        y364 = q.shift(364)
        _put(df, "yoy_win_7", q.shift(357).rolling(15, min_periods=1).mean())   # t-371..t-357 (kenar etkisi yok)
        # geçen yıl aynı "roll_mean_28" penceresi (t-419..t-392) -> büyüme oranı
        prev = q.shift(364 + H).rolling(28, min_periods=7).mean()
        cur = sq.rolling(28, min_periods=1).mean()
        g = _div(cur, prev)
        _put(df, "yoy_growth", g)
        _put(df, "yoy_proj", q.shift(351).rolling(28, min_periods=1).mean() * g.clip(0, 5))

    if "trend" in groups:
        m28 = sq.rolling(28, min_periods=1).mean()
        m91 = sq.rolling(91, min_periods=7).mean()
        _put(df, "trend_28_91", _div(m28, m91))
        # 56 günlük kayan eğim (t'ye göre doğrusal regresyon)
        w = 56
        t = pd.Series(np.arange(len(sq), dtype=float), index=sq.index)
        tt = pd.DataFrame({c: t for c in sq.columns})
        x = sq
        mx = x.rolling(w, min_periods=14).mean()
        mt = tt.where(x.notna()).rolling(w, min_periods=14).mean()
        mxt = (x * tt).rolling(w, min_periods=14).mean()
        mtt = (tt.where(x.notna()) ** 2).rolling(w, min_periods=14).mean()
        slope = (mxt - mx * mt) / (mtt - mt ** 2)
        _put(df, "slope_56", slope)
        _put(df, "slope_56_rel", _div(slope, m91))

    if "open" in groups:
        for w in (7, 28, 91):
            s = sq.where(so == 1).rolling(w, min_periods=1)
            _put(df, f"open_mean_{w}", s.mean())
        st = sq_open.sum(axis=1, min_count=1)
        stm = st.rolling(28, min_periods=1).mean()
        _put(df, "store_open_mean_28", pd.DataFrame({c: stm for c in q.columns}))
    if "open_small" in groups:
        _put(df, "open_mean_28", sq.where(so == 1).rolling(28, min_periods=1).mean())
        _put(df, "open_mean_91", sq.where(so == 1).rolling(91, min_periods=1).mean())

    if "yoy_fix" in groups:
        # build.py'deki yoy_mean_28 center=True ile hesaplanıyor: veri kesim+28'de bittiği için son ~13 test
        # gününde pencere kısalıyor (eğitim/test tutarsızlığı). Aynı pencere (t-378..t-351) kaydırmayla:
        _put(df, "yoy_mean_28", q.shift(351).rolling(28, min_periods=1).mean())
    if "store_yoy" in groups:
        st = q.sum(axis=1, min_count=1)
        cur = st.shift(H).rolling(28, min_periods=7).mean()                 # t-55..t-28
        prev = st.shift(364 + H).rolling(28, min_periods=7).mean()          # geçen yıl aynı bilinen pencere
        ywin = st.shift(351).rolling(28, min_periods=7).mean()              # geçen yıl hedef dönem (t-378..t-351)
        mult = _div(ywin, prev).clip(0, 5)                                  # geçen yılki mevsimsel artış çarpanı
        growth = _div(cur, prev).clip(0, 5)
        _put(df, "store_seas_mult", pd.DataFrame({c: mult for c in q.columns}))
        _put(df, "store_yoy_growth", pd.DataFrame({c: growth for c in q.columns}))
        _put(df, "item_proj_store", sq.rolling(28, min_periods=1).mean() * pd.DataFrame({c: mult for c in q.columns}))
    if "cal_ext" in groups:
        # takvim gelecekte bilinir: kapalı günlere komşuluk ve önümüzdeki 7 günde açık gün sayısı
        o = op.reindex(columns=[q.columns[0]]).iloc[:, 0]
        prev_closed = (o.shift(1) == 0).astype(float)
        # son günün ertesi veri dışında: cumartesi ise kapalı say (mağaza cumartesi kapalı)
        nxt = o.shift(-1).fillna(pd.Series((q.index.dayofweek != 4).astype(float), index=q.index))
        next_closed = (nxt == 0).astype(float)
        xmas = pd.to_datetime([f"{y}-12-25" for y in q.index.year])
        dtx = (xmas - q.index).days
        for name, v in (("prev_closed", prev_closed), ("next_closed", next_closed),
                        ("days_to_xmas", pd.Series(dtx, index=q.index))):
            _put(df, name, pd.DataFrame({c: v for c in q.columns}))
    if "robust" in groups:
        # kırpılmış (winsorize) seviye: ürünün 28+ gün kaydırılmış genişleyen q95'i ile kırpılıp ortalanır
        cap = sq.expanding(min_periods=28).quantile(0.95)
        cl = sq.clip(upper=cap)
        _put(df, "wins_mean_28", cl.rolling(28, min_periods=1).mean())
        _put(df, "wins_mean_91", cl.rolling(91, min_periods=1).mean())
        _put(df, "big_days_91", (sq > cap).astype(float).where(sq.notna()).rolling(91, min_periods=7).sum())
    if "dow_level" in groups:
        # ürünün aynı haftanın günü ortalaması (son 8 hafta: t-28, t-35, ..., t-77)
        same = sum(q.shift(H + 7 * k) for k in range(8)) / 8
        _put(df, "dow_mean_8w", same)
    return df


DROPS = {
    "calendar_noise": ["dom", "month", "is_weekend"],
    "dom": ["dom"],
    "month": ["month"],
    "is_weekend": ["is_weekend"],
    "weekofyear": ["weekofyear"],
}
