# Ajan A — Öznitelik Mühendisliği Sonuçları

**Düzenek:** `experiments/harness.py` (referans LightGBM, Tweedie, ayarlı parametreler, hedef %99 kırpma, n_jobs=1).
Seçim yalnızca **doğrulama katlarında** (kesimler 2011-06-24, 07-22, 08-19) yapıldı. Test (2011-09-16, 10-14, 11-11)
en sonda, seçilen tek set için bir kez çalıştırıldı.

**Dosyalar** (`experiments/agent_a/`)
- `fe_lab.py` — tüm aday öznitelik grupları (deney laboratuvarı)
- `run.py` — deney koşucusu (`--groups`, `--drop`, `--seeds`, `--final`, `--split`)
- `features_extra.py` — **seçilen son set**, kopyala-yapıştır hazır `add_extra_features(df, horizon)`
- `results.jsonl` — tüm koşuların ham sonuçları; `preds_*.parquet` — test tahminleri

**Sızıntı kontrolü:** Her grup iki kez hesaplandı: (1) tüm veriyle, (2) kesim 2011-06-24 sonrası qty=NaN yapılıp
veri kesim+28'de kesilerek. Tüm yeni özniteliklerde fark 0 (yalnızca `next_closed` son günde fark verdi; cumartesi
kuralıyla düzeltildi). İlk sürümde `center=True` kayan pencere kullanan yoy öznitelikleri son ~13 test gününde
farklı çıktı (sızıntı değil, kenar etkisi: pencere kısalıyor) — kaydırma + geriye dönük pencere ile düzeltildi.

> **Not (src'de bulunan küçük tutarsızlık, değiştirilmedi):** `src/features/build.py` içindeki `yoy_mean_28`
> `rolling(28, center=True)` ile hesaplanıyor. Değerlendirmede veri kesim+28'de bittiği için son ~13 test gününde
> bu pencere kısalıyor (eğitimde hep tam pencere) → eğitim/test tutarsızlığı (kesim 06-24 katında 623 satır farklı).
> Eşdeğer, kenar etkisiz hâli: `g.shift(351).rolling(28, min_periods=1).mean()`. Doğrulamada etkisi nötr çıktı
> (`+yoy_fix`: 37.123 → 37.123), çünkü özniteliğin önemi düşük; yine de düzeltilmesi önerilir.

## (a) Deneyler — doğrulama MAE / WAPE

Tohum gürültüsü: aynı öznitelik setiyle yalnızca `bagging_seed/feature_fraction_seed` değişince MAE 37.09–37.19
arasında oynuyor (±0.05). Öznitelik ekleyince sütun örnekleme de değiştiği için **~0.1'in altındaki farklar gürültü**
sayılmalı. Önemli adaylar 3 tohumla (42, 1, 2) ölçüldü.

### Tek tek eklenen gruplar (referans setin üzerine, tohum 42)

| Deney | Eklenen sütunlar | Val MAE | Val WAPE | Kat MAE (06-24 / 07-22 / 08-19) | Δ MAE |
|---|---|---:|---:|---|---:|
| Referans (mevcut final) | — | 37.123 | 85.95 | 32.43 / 40.06 / 38.88 | — |
| + ewm | ewm_7, ewm_28, ewm_91 | 36.990 | 85.64 | 32.28 / 39.80 / 38.90 | −0.13 |
| + ewm_open | kapalı günleri atlayan EWM (7/28/91) | 37.108 | 85.90 | 32.32 / 39.89 / 39.12 | −0.02 |
| + dist | roll_med_28, q25/q75/q90_91, max_28/91, nz_mean_91, cv_91 | 36.991 | 85.59 | 32.03 / 40.28 / 38.67 | −0.13 |
| + dist_small | roll_med_28, nz_mean_91 | 37.065 | 85.84 | 32.49 / 39.69 / 39.01 | −0.06 |
| + recency | days_since_sale, nz_days_91 | 37.038 | 85.72 | 32.15 / 40.14 / 38.82 | −0.09 |
| + dowprof | item_dow_ratio (ürün×gün / ürün genel, genişleyen, 28 kaydırılmış) | 37.160 | 86.04 | 32.47 / 40.06 / 38.95 | +0.04 |
| + dowprof_store | store_dow_ratio (mağaza geneli gün etkisi) | 37.062 | 85.80 | 32.29 / 40.06 / 38.83 | −0.06 |
| + lags_extra | gecikme 49, 63, 91, 182, 364 | 37.075 | 85.79 | 32.09 / 40.13 / 39.01 | −0.05 |
| **+ yoy** | yoy_win_7, yoy_growth, yoy_proj | **36.857** | **85.26** | 31.79 / 40.02 / 38.75 | **−0.27** |
| + yoy_fix | yoy_mean_28'in kenar etkisiz hâli | 37.123 | 85.96 | 32.45 / 40.05 / 38.86 | 0.00 |
| + trend | trend_28_91, slope_56, slope_56_rel | 37.119 | 85.93 | 32.34 / 40.20 / 38.82 | 0.00 |
| + open | open_mean_7/28/91 (yalnız açık günler), store_open_mean_28 | 37.206 | 86.21 | 32.83 / 39.99 / 38.80 | +0.08 |
| + open_small | open_mean_28, open_mean_91 | 37.068 | 85.83 | 32.39 / 39.96 / 38.86 | −0.06 |
| + dow_level | dow_mean_8w (aynı gün son 8 hafta, t-28..t-77) | 37.137 | 85.96 | 32.31 / 40.21 / 38.89 | +0.01 |

`lags_extra` sütunları bilerek `xlag_*` diye adlandırıldı: `train_matrix` `lag_` ile başlayan sütunlarda NaN olan
satırları attığı için `lag_364` adı eğitim verisinin ilk yılını silerdi.

### Çıkarma (ablation, tohum 42)

| Deney | Val MAE | Val WAPE | Kat MAE | Δ MAE |
|---|---:|---:|---|---:|
| − dom, month, is_weekend | 36.997 | 85.67 | 32.34 / 39.89 / 38.76 | −0.13 |
| − dom | 36.990 | 85.66 | 32.42 / 39.95 / 38.60 | −0.13 |
| − weekofyear | 37.313 | 86.45 | 32.92 / 40.03 / 38.99 | +0.19 (zararlı, tutuldu) |

### Birikimli setler

| Deney | Val MAE | Val WAPE | Kat MAE | Δ MAE |
|---|---:|---:|---|---:|
| C1 = yoy + ewm | 36.808 | 85.09 | 31.42 / 40.14 / 38.86 | −0.32 |
| C2 = yoy + ewm + dist | 36.959 | 85.51 | 31.91 / 40.06 / 38.90 | −0.16 |
| C3 = yoy + ewm + recency | 36.808 | 85.12 | 31.59 / 39.94 / 38.89 | −0.32 |
| **C4 = yoy + ewm − (dom, month, is_weekend)** | **36.721** | **84.93** | 31.58 / 39.92 / 38.67 | **−0.40** |
| C4 + store_yoy (store_seas_mult, store_yoy_growth, item_proj_store) | 36.793 | 85.05 | 31.36 / 40.11 / 38.91 | −0.33 |
| C4 + cal_ext (prev_closed, next_closed, days_to_xmas) | 36.707 | 84.93 | 31.75 / 39.81 / 38.57 | −0.42 (C4'e göre nötr) |
| C4 + robust (wins_mean_28/91, big_days_91) | 36.829 | 85.24 | 32.02 / 39.88 / 38.59 | −0.29 |

`cal_ext` C4'e göre fark yaratmadı (−0.01, gürültü içinde) → sadelik için alınmadı.

### 3 tohum ortalaması (42, 1, 2)

| Set | Val MAE (ort.) | Tohumlar |
|---|---:|---|
| Referans | 37.137 | 37.123 / 37.094 / 37.194 |
| − dom, month, is_weekend | 36.965 | 36.997 / 36.946 / 36.953 |
| + yoy | 36.893 | 36.857 / 36.898 / 36.924 |
| C1 = yoy + ewm | 36.834 | 36.808 / 36.939 / 36.756 |
| **C4 = yoy + ewm − takvim gürültüsü** | **36.780** | 36.721 / 36.791 / 36.827 |

Toplam ~37 doğrulama değerlendirmesi (her biri 3 kat) + 2 test değerlendirmesi.

## (b) Seçilen son öznitelik seti

**Eklenen (6):** `ewm_7`, `ewm_28`, `ewm_91`, `yoy_win_7`, `yoy_growth`, `yoy_proj`
**Çıkarılan (3):** `dom`, `month`, `is_weekend`

Kullanım:
```python
from src.features.build import add_features
from experiments.agent_a.features_extra import add_extra_features
feat = add_features(df, lags, windows, horizon)
feat = add_extra_features(feat, horizon)          # drop_calendar=False ile takvim sütunları korunur
```
(Aynı sonucu veren komut: `python experiments/agent_a/run.py --name FINAL --final` → val MAE 36.721.)

`experiments/agent_a/features_extra.py`:
```python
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
```

## (c) Seçilen setin doğrulama ve test sonuçları (tohum 42)

| Model | Bölüm | MAE | WAPE | RMSE | Kat MAE |
|---|---|---:|---:|---:|---|
| Referans LightGBM | val | 37.123 | 85.95 | 121.94 | 32.43 / 40.06 / 38.88 |
| **Seçilen set (C4)** | val | **36.721** | **84.93** | 122.19 | 31.58 / 39.92 / 38.67 |
| MA-28 baseline | val | 48.20 | — | — | — |
| Referans LightGBM | test | **42.727** | **79.83** | 144.79 | 38.47 / 46.86 / 42.86 |
| Seçilen set (C4) | test | 42.892 | 80.07 | 146.28 | 38.15 / 47.24 / 43.28 |
| MA-28 baseline (rapordan) | test | 53.82 | 100.6 | 146.95 | 49.0 / 56.8 / 55.7 |

Test kesimleri: 2011-09-16 / 10-14 / 11-11.

**Yorum (dürüst değerlendirme):**
- Doğrulamada seçilen set referanstan 0.40 MAE (%1.1) daha iyi; 3 tohum ortalamasında fark 0.36 ve her tohumda
  ve her doğrulama katında tutarlı yönde.
- **Testte bu kazanç taşınmadı:** 42.89'a karşı 42.73 (+0.17, %0.4 daha kötü). İlk test katında iyileşme var (−0.32),
  ikinci ve üçüncüde (Ekim–Aralık, Noel sezonu) kötüleşme var (+0.38, +0.43). Kurala uygun olarak test sonucuna
  bakılıp geri dönülmedi.
- Sonuç: bu 3 katlık doğrulama düzeneğinde öznitelik eklemenin etkisi ±0.4 MAE civarında; bu, katlar arası
  dağılım kaymasının (yaz → Noel sezonu) yanında küçük. Mevcut referans öznitelik seti zaten doymuş görünüyor;
  denenen 17 grubun hiçbiri tek başına 0.3'ten fazla iyileştirme sağlamadı. Daha büyük kazanç muhtemelen
  öznitelikten değil, kayıp fonksiyonu/hedef tarafından gelir (MAE ölçülüyor ama Tweedie ortalama tahmin ediyor;
  düzensiz talepte MAE-optimal tahmin medyana yakın, ortalamanın altındadır).
- Öneri: C4 setini "referansla eşdeğer" kabul edin; yalnızca test sonucuna göre karar verilemez. Üretime
  alınacaksa `yoy_mean_28` kenar etkisi düzeltmesi (yukarıdaki not) daha güvenli bir değişikliktir.
