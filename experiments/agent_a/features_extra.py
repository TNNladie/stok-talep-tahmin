"""Ajan A — seçilen ek öznitelikler (doğrulama katlarında seçildi).

Kullanım (add_features çıktısı üzerine):
    feat = add_features(df, lags, windows, horizon)
    feat = add_extra_features(feat, horizon)

Eklenen sütunlar
  ewm_7, ewm_28, ewm_91 : t-28'e kadar olan qty'nin üstel ağırlıklı ortalaması (span 7/28/91)
  yoy_win_7             : geçen yılın aynı günü ±7 gün ortalaması (t-371..t-357)
  yoy_growth            : roll_mean_28 (t-55..t-28) / geçen yıl aynı pencere (t-419..t-392)
  yoy_proj              : geçen yıl hedef dönemi (t-378..t-351 ortalaması) x yoy_growth (0-5 kırpılmış)
Çıkarılan sütunlar (drop_calendar=True): dom, month, is_weekend (gürültü/yinelenen bilgi:
  is_weekend ⊂ dow, month ≈ weekofyear).

Sızıntı: t günü için en yakın kullanılan qty t-28'dir (ewm: shift(28); yoy: shift(351) ve üstü).
Pencereler "center=True" yerine kaydırma + geriye dönük rolling ile hesaplanır; böylece veri kesim+28'de
bittiğinde son test günlerinde pencere kısalmaz (eğitim/test tutarlılığı).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DROP_CALENDAR = ["dom", "month", "is_weekend"]


def _to_long(df: pd.DataFrame, wide: pd.DataFrame) -> np.ndarray:
    s = wide.unstack()  # index: (item_id, date)
    idx = pd.MultiIndex.from_arrays([df["item_id"].to_numpy(), df["date"].to_numpy()])
    return s.reindex(idx).to_numpy()


def add_extra_features(df: pd.DataFrame, horizon: int = 28, drop_calendar: bool = True) -> pd.DataFrame:
    df = df.copy()
    h = horizon
    # Geniş tablo: satır = gün (kesintisiz takvim), sütun = ürün. Gelecek satırlarda qty NaN olabilir.
    q = df.pivot(index="date", columns="item_id", values="qty").sort_index()
    q = q.reindex(pd.date_range(q.index.min(), q.index.max(), freq="D"))
    sq = q.shift(h)                                           # t-28'deki talep

    new = {}
    for span in (7, 28, 91):                                  # üstel ağırlıklı ortalamalar
        new[f"ewm_{span}"] = sq.ewm(span=span, min_periods=1).mean()

    new["yoy_win_7"] = q.shift(357).rolling(15, min_periods=1).mean()          # t-371..t-357
    prev = q.shift(364 + h).rolling(28, min_periods=7).mean()                  # t-419..t-392
    cur = sq.rolling(28, min_periods=1).mean()                                 # t-55..t-28 (= roll_mean_28)
    growth = cur / prev.where(prev != 0)
    new["yoy_growth"] = growth
    new["yoy_proj"] = q.shift(351).rolling(28, min_periods=1).mean() * growth.clip(0, 5)  # t-378..t-351

    for name, wide in new.items():
        df[name] = _to_long(df, wide)
    if drop_calendar:
        df = df.drop(columns=[c for c in DROP_CALENDAR if c in df.columns])
    return df
