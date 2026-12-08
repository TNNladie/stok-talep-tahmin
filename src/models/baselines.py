"""Baseline modeller. Her fonksiyon: (geçmiş seri, ufuk) -> tahmin dizisi."""
import numpy as np
import pandas as pd


def persistence(history: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(history[-1], horizon).astype(float)


def seasonal_naive(history: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    last = history[-season:]
    return np.resize(last, horizon).astype(float)


def moving_average(history: np.ndarray, horizon: int, window: int = 7) -> np.ndarray:
    return np.repeat(history[-window:].mean(), horizon)


def open_median_level(hist, window: int = 28) -> "pd.Series":
    """Ürün başına son `window` AÇIK günün satış medyanı (kapalı günler sayılmaz).
    hist: item_id, date, qty, is_open sütunlu geçmiş tablo. Düzensiz (toptan) talepte ortalamadan
    çok daha dayanıklıdır; MAE için koşullu medyan en iyi nokta tahminidir."""
    h = hist[hist["is_open"] == 1] if "is_open" in hist else hist
    return h.sort_values("date").groupby("item_id")["qty"].apply(lambda s: s.tail(window).median())


def open_mean_level(hist, window: int = 28) -> "pd.Series":
    """Ürün başına son `window` AÇIK günün satış ortalaması (kapalı günler sayılmaz). `ma_28_open` taban modeli
    bunu açık günlerde sabit tahmin, kapalı günlerde 0 olarak kullanır (mağaza takvimi önceden bilinir)."""
    h = hist[hist["is_open"] == 1] if "is_open" in hist else hist
    return h.sort_values("date").groupby("item_id")["qty"].apply(lambda s: s.tail(window).mean())


BASELINES = {
    "persistence": persistence,
    "seasonal_naive_7": seasonal_naive,
    "ma_7": lambda h, n: moving_average(h, n, 7),
    "ma_28": lambda h, n: moving_average(h, n, 28),
}
