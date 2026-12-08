"""l3 son modeller.

predict(df, cut, horizon)               TOPLAM/STOK çıktısı: Poisson LightGBM, top150 tablosu (50 ürün x5 ağırlık),
                                        haftalık blok bootstrap x3 ortalaması, ürün öznitelikleri (mağaza sezon öznitelikleri
                                        dev'de kazandırmadığı için KAPALI; store=True ile açılabilir). Kalibrasyon yok (dev'de kötüleştirdi).
predict_daily_variant(df, cut, horizon) günlük MAE dostu: Tweedie 1.9 (%99 kırpma) + 0.4 x açık gün medyanı.
predict_store_features(...)             aynı toplam model, mağaza sezon öznitelikleri AÇIK (karşılaştırma için).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.r3.l3 import lib  # noqa: E402

TOTAL_CFG = dict(N=150, w50=5.0, train_hh=(28,), pred="fixed28", store=False, objective="poisson", clip=None,
                 boot=3, half_life=180, seed=42)
DAILY_CFG = dict(N=50, objective="tweedie", tw=1.9, clip=0.99, store=True, train_hh=(28,), pred="fixed28")
BLEND = 0.4


def predict(df, cut, horizon):
    return lib.cached_fit_predict(df, cut, horizon, TOTAL_CFG)[["item_id", "date", "pred"]]


def predict_store_features(df, cut, horizon):
    return lib.cached_fit_predict(df, cut, horizon, {**TOTAL_CFG, "store": True})[["item_id", "date", "pred"]]


def predict_daily_variant(df, cut, horizon):
    o = lib.cached_fit_predict(df, cut, horizon, DAILY_CFG)
    return o[["item_id", "date"]].assign(pred=(1 - BLEND) * o["pred"].to_numpy() + BLEND * o["med28"].to_numpy())
