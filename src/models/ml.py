"""Global ağaç modelleri: tüm ürünler tek modelde eğitilir."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# Sıfır yığılmalı talep için varsayılan kayıp fonksiyonları. LightGBM ve XGBoost aynı
# (tweedie) kaybı kullanır ki karşılaştırma adil olsun; config ile değiştirilebilir.
DEFAULT_OBJECTIVE = {"xgboost": "reg:tweedie", "lightgbm": "tweedie"}


def make_model(name: str, params: dict):
    params = dict(params or {})
    if name == "random_forest":
        return RandomForestRegressor(random_state=42, **params)
    if name == "xgboost":
        params.setdefault("objective", DEFAULT_OBJECTIVE["xgboost"])
        return XGBRegressor(random_state=42, **params)
    if name == "lightgbm":
        params.setdefault("objective", DEFAULT_OBJECTIVE["lightgbm"])
        return LGBMRegressor(random_state=42, **params)
    raise ValueError(f"Bilinmeyen model: {name}")


class SeedBag:
    """Aynı modelin farklı random_state ile eğitilmiş kopyalarının ortalaması (varyansı azaltır)."""

    def __init__(self, name: str, params: dict, seeds=(42, 1, 2, 3, 4)):
        self.name, self.params, self.seeds = name, dict(params or {}), list(seeds)
        self.models_ = []

    def fit(self, X, y, sample_weight=None):
        self.models_ = []
        for s in self.seeds:
            m = make_model(self.name, self.params)
            m.set_params(random_state=s)
            m.fit(X, y, sample_weight=sample_weight)
            self.models_.append(m)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models_], axis=0)


def time_weights(dates: pd.Series, half_life: float | None) -> np.ndarray | None:
    """Üstel zaman ağırlığı: en son gün 1, `half_life` gün öncesi 0.5. None = ağırlıksız."""
    if not half_life:
        return None
    age = (dates.max() - dates).dt.days.to_numpy()
    return 0.5 ** (age / half_life)


ML_MODELS = ["random_forest", "xgboost", "lightgbm"]
# "ensemble": 5 tohumlu LightGBM ortalaması ile son 28 açık günün medyanının harmanı (configs: ensemble)
FINAL_MODEL = "ensemble"
# "ensemble_total": ensemble günlük profili + 28 günlük toplam modeli (src/models/total.py); stok politikası çıktısı
TOTAL_MODEL = "ensemble_total"
# "stock": baz talep + λ × toptan ayrıştırmalı toplam çıktı (src/models/stock.py, Tur 3); stok önerisi için KULLANILAN çıktı
STOCK_MODEL = "stock"
