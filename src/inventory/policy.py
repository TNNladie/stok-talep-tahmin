"""Haftalık tahminden sipariş önerisi: periyodik gözden geçirmeli, "order-up-to" (S) politikası.

Koruma süresi P = L + R gündür (L: tedarik süresi, R: gözden geçirme aralığı); hafta cinsinden P_w = (L + R) / 7.
  D_P   = tahmin haftalarından P_w haftalık beklenen talep (kesirli hafta orantılı alınır)
  SS    = z * sigma_hafta * sqrt(P_w)         (z = normal dağılım, hizmet düzeyi kuantili)
  S     = D_P + SS                            (order-up-to düzeyi)
  Q     = max(0, S - eldeki_stok)             (eldeki stok = eldeki + yoldaki sipariş)
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class Recommendation:
    safety_stock: float
    reorder_point: float
    order_up_to: float
    order_qty: float
    should_order: bool


def protection_demand(forecast_weeks: np.ndarray, period_weeks: float) -> float:
    """İlk `period_weeks` haftalık beklenen talep; kesirli hafta orantılı alınır, tahmin yetmezse son hafta tekrarlanır."""
    f = np.asarray(forecast_weeks, dtype=float)
    if f.size == 0:
        raise ValueError("Tahmin boş olamaz")
    n = int(np.ceil(period_weeks))
    if f.size < n:
        f = np.concatenate([f, np.full(n - f.size, f[-1])])
    w = np.clip(period_weeks - np.arange(f.size), 0.0, 1.0)
    return float(np.sum(f * w))


def recommend(
    forecast_weeks: np.ndarray,
    residual_std_week: float,
    on_hand: float,
    lead_time_days: float = 7,
    review_period_days: float = 7,
    service_level: float = 0.95,
) -> Recommendation:
    """Sipariş önerisi. `on_hand` eldeki stok artı yoldaki siparişlerdir (stok pozisyonu).

    reorder_point: tedarik süresi boyunca beklenen talep + güvenlik stoku (stok pozisyonu bunun altındaysa sipariş gerekir).
    should_order: order_qty > 0 ise True.
    """
    z = float(norm.ppf(service_level))
    p_weeks = (lead_time_days + review_period_days) / 7.0
    d_p = protection_demand(forecast_weeks, p_weeks)
    ss = z * float(residual_std_week) * np.sqrt(p_weeks)
    s = d_p + ss
    rop = protection_demand(forecast_weeks, lead_time_days / 7.0) + z * float(residual_std_week) * np.sqrt(lead_time_days / 7.0)
    q = max(0.0, s - on_hand)
    return Recommendation(float(ss), float(rop), float(s), float(q), bool(q > 0))


def quantile_curve(quantiles: dict[float, float], levels: np.ndarray | float) -> np.ndarray:
    """Kuantil sözlüğünden `levels` düzeylerindeki değerleri verir (vektörel; `quantile_at`in çekirdeği).

    Aralık içinde doğrusal enterpolasyon; dışında (örn. %99 ya da u -> 1) son iki kuantilden tahmin edilen normal kuyruk
    ölçeğiyle uzatılır (üst uç: q90-q95, alt uç: q05-q10 segmenti). Kuantiller monoton yapılır, sonuç >= 0'dır.
    """
    if not quantiles:
        raise ValueError("Kuantil sözlüğü boş olamaz")
    qs = np.array(sorted(quantiles), dtype=float)
    vs = np.maximum.accumulate(np.array([quantiles[q] for q in qs], dtype=float))
    lv = np.atleast_1d(np.asarray(levels, dtype=float))
    out = np.interp(lv, qs, vs)
    if len(qs) >= 2:
        for (i, j), edge, mask in (((-2, -1), -1, lv > qs[-1]), ((0, 1), 0, lv < qs[0])):
            if mask.any():
                sigma = (vs[j] - vs[i]) / (norm.ppf(qs[j]) - norm.ppf(qs[i]))  # uç segmentten normal ölçek
                out[mask] = vs[edge] + sigma * (norm.ppf(np.clip(lv[mask], 1e-9, 1 - 1e-9)) - norm.ppf(qs[edge]))
    return np.maximum(out, 0.0)


def quantile_at(quantiles: dict[float, float], level: float, tail: str = "normal") -> float:
    """Kuantil sözlüğünden `level` düzeyindeki değeri doğrusal enterpolasyonla verir.

    Aralığın dışında (örn. %99 için en yüksek kuantil %95): tail="normal" ise son iki kuantilden tahmin edilen
    normal kuyruk ölçeğiyle uzatılır, tail="clip" ise uç değer döner. Kuantiller monoton yapılır, sonuç >= 0'dır.
    """
    if not quantiles:
        raise ValueError("Kuantil sözlüğü boş olamaz")
    qs = np.array(sorted(quantiles), dtype=float)
    if tail == "clip" or len(qs) < 2:
        vs = np.maximum.accumulate(np.array([quantiles[q] for q in qs], dtype=float))
        return float(max(0.0, np.interp(level, qs, vs)))
    return float(quantile_curve(quantiles, level)[0])


def empirical_tail_quantile(
    point_sum: float, scale: float, residuals: np.ndarray, level: float = 0.99, min_n: int = 500
) -> float | None:
    """Artık havuzundan deneysel kuyruk kuantili: point_sum + scale * q_level(residuals).

    Havuzda en az `min_n` ölçekli artık varsa deneysel değeri (negatif olamaz), yoksa None döndürür; çağıran
    None durumunda normal kuyruk uzatmasına (`quantile_at`) düşer. Ağır sağ kuyruk nedeniyle normal uzatma %99'da
    düşük kalır.
    """
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < min_n:
        return None
    return float(max(0.0, point_sum + scale * np.quantile(r, level)))


def recommend_quantile(
    total_quantiles: dict[float, float],
    service_level: float,
    on_hand: float,
    lead_time_days: float = 7,
    review_period_days: float = 7,
    total_weeks: float = 2.0,
    lead_time_quantiles: dict[float, float] | None = None,
) -> Recommendation:
    """Koruma süresi (P = L + R) toplam talebinin kuantilinden order-up-to politikası.

    total_quantiles: P süresi toplam talebinin kuantilleri ({düzey: adet}); `total_weeks` P_w = (L+R)/7 ile eşleşmelidir
    (varsayılan 14 gün = 2 hafta). order_up_to = hizmet düzeyindeki kuantil; safety_stock = order_up_to - medyan;
    order_qty = max(0, order_up_to - on_hand). reorder_point: `lead_time_quantiles` (L süresi toplamı) verilirse o
    kuantil, yoksa order_up_to (periyodik gözden geçirmede stok pozisyonu S'nin altındaysa sipariş verilir).
    """
    p_weeks = (lead_time_days + review_period_days) / 7.0
    if not np.isclose(total_weeks, p_weeks):
        raise ValueError(f"Toplam talep süresi ({total_weeks} hf) koruma süresine ({p_weeks} hf) eşit olmalı")
    s = quantile_at(total_quantiles, service_level)
    ss = s - quantile_at(total_quantiles, 0.5)
    rop = quantile_at(lead_time_quantiles, service_level) if lead_time_quantiles else s
    q = max(0.0, s - on_hand)
    return Recommendation(float(ss), float(rop), float(s), float(q), bool(q > 0))
