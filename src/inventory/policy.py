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
