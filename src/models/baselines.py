"""Temel tahmin yöntemleri (haftalık, ürün bazlı, vektörleştirilmiş).

Her fabrika ``fit_predict(history, future)`` imzalı bir fonksiyon döndürür; future yalnızca item_id, week, h içerir.
"""
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

WEEK = pd.Timedelta(weeks=1)


def _wide(history: pd.DataFrame, col: str = "qty") -> pd.DataFrame:
    """Hafta x ürün matrisi; eksik haftalar 0 (qty) ile doldurulur, origin'e kadar tam aralık."""
    p = history.pivot_table(index="week", columns="item_id", values=col, aggfunc="first")
    full = pd.date_range(p.index.min(), p.index.max(), freq="W-MON")
    return p.reindex(full).fillna(0.0)


def _to_rows(future: pd.DataFrame, items: pd.Index, mat: np.ndarray) -> np.ndarray:
    """(ürün x h) matrisinden future satırlarına karşılık gelen değerleri alır."""
    idx = items.get_indexer(future["item_id"])
    out = np.zeros(len(future))
    ok = idx >= 0
    out[ok] = mat[idx[ok], future["h"].to_numpy()[ok] - 1]
    return out


def _hmax(future: pd.DataFrame) -> int:
    return int(future["h"].max())


def _naive_mat(w: pd.DataFrame, H: int) -> np.ndarray:
    return np.repeat(w.iloc[-1].to_numpy()[:, None], H, axis=1)


def naive() -> Callable:
    """Son gözlenen hafta değeri."""

    def fit_predict(history, future):
        w = _wide(history)
        return _to_rows(future, w.columns, _naive_mat(w, _hmax(future)))

    return fit_predict


def seasonal_naive(season: int = 52) -> Callable:
    """Hedef haftadan `season` hafta önceki değer; yoksa naive."""

    def fit_predict(history, future):
        w = _wide(history)
        H = _hmax(future)
        origin = w.index[-1]
        base = _naive_mat(w, H)
        for h in range(1, H + 1):
            t = origin + h * WEEK - season * WEEK
            if t in w.index:
                base[:, h - 1] = w.loc[t].to_numpy()
        return _to_rows(future, w.columns, base)

    return fit_predict


def moving_average(k: int) -> Callable:
    """Son k haftanın ortalaması."""

    def fit_predict(history, future):
        w = _wide(history)
        m = w.iloc[-k:].mean().to_numpy()
        return _to_rows(future, w.columns, np.repeat(m[:, None], _hmax(future), axis=1))

    return fit_predict


def moving_median(k: int = 8) -> Callable:
    """Son k haftanın medyanı."""

    def fit_predict(history, future):
        w = _wide(history)
        m = w.iloc[-k:].median().to_numpy()
        return _to_rows(future, w.columns, np.repeat(m[:, None], _hmax(future), axis=1))

    return fit_predict


def ses(alpha: float | None = None) -> Callable:
    """Ürün başına basit üssel düzeltme (alpha None ise optimize); hata durumunda MA4."""

    def fit_predict(history, future):
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing

        w = _wide(history)
        fb = w.iloc[-4:].mean().to_numpy()
        out = fb.copy()
        for j, item in enumerate(w.columns):
            y = w[item].to_numpy()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = SimpleExpSmoothing(y, initialization_method="heuristic")
                    r = m.fit(smoothing_level=alpha, optimized=alpha is None)
                    f = float(r.forecast(1)[0])
                out[j] = f if np.isfinite(f) else fb[j]
            except Exception:
                out[j] = fb[j]
        return _to_rows(future, w.columns, np.repeat(out[:, None], _hmax(future), axis=1))

    return fit_predict


def _croston_sba_one(y: np.ndarray, alpha: float) -> float:
    """Tek seri için Syntetos-Boylan düzeltmeli Croston tahmini."""
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return 0.0
    z = y[nz[0]]
    p = float(nz[0] + 1)
    last = nz[0]
    for t in nz[1:]:
        z = alpha * y[t] + (1 - alpha) * z
        p = alpha * (t - last) + (1 - alpha) * p
        last = t
    return float((1 - alpha / 2) * z / p)


def croston_sba(alpha: float = 0.1) -> Callable:
    """Kesikli talep için Croston-SBA."""

    def fit_predict(history, future):
        w = _wide(history)
        vals = np.array([_croston_sba_one(w[c].to_numpy(), alpha) for c in w.columns])
        return _to_rows(future, w.columns, np.repeat(vals[:, None], _hmax(future), axis=1))

    return fit_predict


def seasonal_ma(k: int = 8) -> Callable:
    """MA(k) x mevsim oranı; oran mağaza düzeyinde (store_qty) bir yıl öncesinden hesaplanır, [0.5, 2.5] aralığına kırpılır."""

    def fit_predict(history, future):
        w = _wide(history)
        H = _hmax(future)
        origin = w.index[-1]
        ma = w.iloc[-k:].mean().to_numpy()
        store = history.groupby("week")["store_qty"].first()
        ratios = np.ones(H)
        den_weeks = [origin - 52 * WEEK - i * WEEK for i in range(k)]
        if all(d in store.index for d in den_weeks):
            den = store.loc[den_weeks].sum()
            for h in range(1, H + 1):
                t = origin + h * WEEK - 52 * WEEK
                num_weeks = [t + i * WEEK for i in (-1, 0, 1, 2)]
                if den > 0 and all(d in store.index for d in num_weeks):
                    # pay k haftaya oranlanır: 4 haftalık toplam / k haftalık toplam
                    ratios[h - 1] = np.clip((store.loc[num_weeks].sum() / 4) / (den / k), 0.5, 2.5)
        return _to_rows(future, w.columns, ma[:, None] * ratios[None, :])

    return fit_predict


BASELINES: dict[str, Callable] = {
    "naive": naive(),
    "seasonal_naive_52": seasonal_naive(52),
    "ma_4": moving_average(4),
    "ma_8": moving_average(8),
    "ma_13": moving_average(13),
    "mmed_8": moving_median(8),
    "ses": ses(),
    "croston_sba": croston_sba(),
    "seasonal_ma_8": seasonal_ma(8),
}
