"""r2_a4 nihai modeller.

predict_daily(df, cut, horizon): günlük MAE için nokta tahmin = mevcut final (5 tohumlu Tweedie-1.9 LightGBM*0.6 + açık gün medyanı*0.4).
predict_total(df, cut, horizon): stok planlaması için; ürün başına 28g toplam tahmini T̂ = K*(Poisson-günlük toplamı + MA-28*28 + doğrudan toplam modeli)/3,
  günlere final şekliyle dağıtılır: gün = final * (T̂/Σfinal)^BETA   (BETA=1 tam dağıtım; 0.8 seçildi, MAE ödünleşimi için).
Tüm fonksiyonlar cut sonrası qty kullanmaz (harness.evaluate çağrı biçimi). Ara tahminler cache/ altında cut bazında önbelleklenir.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lib import *  # noqa
from lib import _key
from totalmodel import fit_total, predict_total_sum

K, BETA, MEDIAN_W = 0.95, 0.8, 0.4


def _final_bag(df, cut):
    return daily_pred(df, cut, "final_bag", objective="tweedie", power=1.9, clip_q=0.99, seeds=(42, 1, 2, 3, 4))


def predict_daily(df, cut, horizon=H):
    return blend_median(_final_bag(df, cut), df, cut, MEDIAN_W)


def _tot_tw(df, cut):
    f = _key("tottw", cut).with_suffix(".pkl")
    if f.exists():
        return pd.read_pickle(f)
    s = predict_total_sum(fit_total(df, cut, params=dict(objective="tweedie", tweedie_variance_power=1.3)), df, cut)
    s.to_pickle(f)
    return s


def total_level(df, cut):
    """Ürün başına 28 günlük toplam talep tahmini T̂ (K uygulanmış)."""
    poi = daily_pred(df, cut, "poi_cNone", objective="poisson", clip_q=None).groupby("item_id").pred.sum()
    hist = df[df["date"] <= cut].sort_values("date")
    ma = hist.groupby("item_id")["qty"].apply(lambda s: s.tail(28).mean()) * 28
    tt = _tot_tw(df, cut)
    items = ma.index
    return K * (poi.reindex(items) + ma + tt.reindex(items)) / 3


def predict_total(df, cut, horizon=H):
    fin = predict_daily(df, cut, horizon)
    That = total_level(df, cut)
    fs = fin.groupby("item_id")["pred"].transform("sum")
    ratio = (fin["item_id"].map(That) / fs.where(fs > 0)).fillna(1.0)
    out = fin.copy()
    out["pred"] = fin["pred"].to_numpy() * ratio.to_numpy() ** BETA
    return out[["item_id", "date", "pred"]]
