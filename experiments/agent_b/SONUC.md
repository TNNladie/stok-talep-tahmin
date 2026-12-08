# Ajan B — Kayıp Fonksiyonu & Hiperparametre: Sonuçlar

Tüm seçimler yalnızca **doğrulama katlarında** (`split="val"`: 2011-06-24, 07-22, 08-19) yapıldı.
Öznitelik seti değiştirilmedi (`harness.make_feat`). Toplam **48 doğrulama değerlendirmesi** + seçilen tek
konfigürasyon için **1 test değerlendirmesi**. `n_jobs=1`.

Kodlar: `common.py` (öznitelik önbelleği, `fit_predict`, ölçek taraması), `p1_objectives.py`, `p2_clip_weight.py`,
`p3_optuna.py`, `p4_xgb.py`, `p5_final_test.py`. Ham kayıtlar: `results.jsonl`, `optuna_tw19_hl180.csv`,
tahminler `preds/`.

## Özet bulgular

- **Kayıp yüzeyi çok düz.** Ölçek katsayısı uygulandıktan sonra makul tüm kayıplar 36.6–36.8 aralığında
  (L2 ve Poisson hariç). Aynı konfigürasyondaki çok küçük farklar bile (#24 ile #31: yalnızca `reg_alpha=0.001`)
  ~0.03 MAE oynatıyor; 0.1'in altındaki farklar gürültü düzeyinde sayılmalı.
- **Tweedie gücü artınca MAE düşüyor**: 1.1 → 38.69, 1.7 → 37.12, 1.9 → 36.96 (ölçeksiz). Güç arttıkça
  model büyük değerlere daha az ağırlık veriyor, medyana yaklaşıyor.
- `regression_l1` / `quantile(0.5)` (doğrudan medyan) ve `huber(alpha=5)` tweedie 1.9 ile aynı seviyede.
  Quantile 0.5 sıfır yığılmasında sorun yaratmadı. `log1p+L2` ölçeksiz en iyi ham sonuçlardan (36.77) ama
  ölçekle iyileşmiyor (s*≈1.1). Saf L2 (45.47) ve Poisson (40.35) belirgin kötü.
- **Ölçek katsayısı**: neredeyse tüm modellerde s*<1 (0.6–0.9). Bu yalnızca "ortalama vs medyan" etkisi değil;
  medyanı hedefleyen L1 bile s*≈0.78 istiyor → doğrulama dönemindeki seviye eğitim geçmişine göre düşük
  (seviye kayması). Zaman ağırlıklandırma bu ihtiyacı azaltıyor (hl=180'de s*=0.85–0.875).
  Kat bazında en iyi ölçek de oynak: 0.725 / 0.95 / 0.925 → ölçeğin kazancı küçük (~0.15 MAE) ve kırılgan.
- **Kırpma kantili** tweedie 1.9 için önemsiz (yok / 0.95 / 0.98 / 0.99 / 0.995 / medyan+5·MAD: 36.70–36.79).
  Yüksek güçlü Tweedie zaten sıçramalara dayanıklı. 0.99 korundu.
- **Zaman ağırlığı** (yarı ömür 180 gün) en tutarlı küçük kazanç: tweedie 1.9'da 36.96 → 36.71 (ölçeksiz).
- **Kapalı günler**: ağırlığı 0 yapmak veya eğitimden çıkarmak hafif kötüleştirdi (modeli is_open
  özniteliği zaten iyi öğreniyor). Kapalı günler tutuldu.
- **Optuna (14 deneme, TPE)**: en iyi deneme (t2, 36.554) başlangıç noktasından (t0, mevcut ayarlı
  parametreler, 36.564) yalnızca 0.01 iyi — gürültü. t2 daha düşük ölçek (0.725) istiyor ve ham MAE'si
  daha kötü (37.17 vs 36.71); bu yüzden **t0 (mevcut ayarlı parametreler) seçildi**. Hiperparametreler
  darboğaz değil.
- **XGBoost**: tweedie 1.9 + hl=180 + (max_depth 6, lr 0.03, 1000 ağaç, min_child_weight 5) ölçekle 36.78;
  `reg:absoluteerror` 36.82. LightGBM'in ~0.2 gerisinde.

## (a) Tüm doğrulama deneyleri

MAE/WAPE: katların ortalaması (ölçeksiz). `s*`: val katlarında 0.60–1.20 arasında (0.025 adım) seçilen
ölçek; `MAE (s*)`: o ölçekle MAE. Referans: MA-28 val MAE 48.20; mevcut final LightGBM 37.12 (#1).
Deneyler 1–30 mevcut ayarlı parametrelerle (`configs/tuned_params.yaml`, power hariç), kırpma 0.99 (aksi
belirtilmedikçe). `hl` = yarı ömür (gün). Optuna denemelerinin parametreleri `optuna_tw19_hl180.csv`'de.

| # | Deney | Model | MAE | WAPE | Kat MAE | s* | MAE (s*) | WAPE (s*) |
|---|---|---|---|---|---|---|---|---|
| 1 | tweedie1.7 (referans) | lightgbm | 37.123 | 85.95 | 32.43, 40.06, 38.88 | 0.775 | 36.732 | 84.90 |
| 2 | tweedie1.1 | lightgbm | 38.689 | 89.82 | 35.11, 41.17, 39.79 | 0.625 | 36.996 | 85.51 |
| 3 | tweedie1.3 | lightgbm | 38.095 | 88.39 | 34.26, 40.63, 39.39 | 0.650 | 36.954 | 85.40 |
| 4 | tweedie1.5 | lightgbm | 37.454 | 86.82 | 33.26, 40.05, 39.05 | 0.725 | 36.810 | 85.08 |
| 5 | tweedie1.9 | lightgbm | 36.955 | 85.53 | 32.08, 40.02, 38.77 | 0.825 | 36.708 | 84.85 |
| 6 | poisson | lightgbm | 40.349 | 93.80 | 37.32, 43.00, 40.73 | 0.600 | 37.208 | 86.05 |
| 7 | regression_l1 | lightgbm | 37.016 | 85.72 | 32.41, 40.15, 38.48 | 0.775 | 36.639 | 84.69 |
| 8 | quantile0.5 | lightgbm | 37.046 | 85.80 | 32.53, 40.16, 38.44 | 0.800 | 36.673 | 84.80 |
| 9 | regression_l2 | lightgbm | 45.467 | 106.03 | 43.84, 47.55, 45.01 | 0.600 | 38.959 | 90.33 |
| 10 | huber_a5 | lightgbm | 36.881 | 85.35 | 31.99, 40.21, 38.45 | 0.875 | 36.744 | 84.95 |
| 11 | huber_a20 | lightgbm | 37.196 | 86.19 | 32.87, 40.23, 38.49 | 0.775 | 36.739 | 84.96 |
| 12 | huber_a80 | lightgbm | 40.161 | 93.50 | 37.91, 42.19, 40.38 | 0.600 | 37.133 | 85.92 |
| 13 | log1p+L2 | lightgbm | 36.767 | 84.98 | 31.31, 39.98, 39.01 | 1.100 | 36.729 | 84.94 |
| 14 | log1p+L2+smear | lightgbm | 37.358 | 86.62 | 33.27, 39.82, 38.99 | 0.750 | 36.708 | 84.89 |
| 15 | tweedie1.9 clip=None | lightgbm | 37.024 | 85.70 | 32.21, 39.90, 38.97 | 0.800 | 36.707 | 84.84 |
| 16 | tweedie1.9 clip=0.95 | lightgbm | 36.927 | 85.46 | 32.02, 39.77, 38.99 | 0.825 | 36.701 | 84.82 |
| 17 | tweedie1.9 clip=0.98 | lightgbm | 37.008 | 85.68 | 32.30, 39.83, 38.90 | 0.800 | 36.727 | 84.89 |
| 18 | tweedie1.9 clip=0.995 | lightgbm | 37.068 | 85.81 | 32.26, 39.74, 39.20 | 0.800 | 36.793 | 85.03 |
| 19 | tweedie1.9 clip=('mad', 5) | lightgbm | 36.941 | 85.50 | 32.09, 39.84, 38.89 | 0.825 | 36.722 | 84.87 |
| 20 | regression_l1 clip=None | lightgbm | 37.065 | 85.84 | 32.50, 40.15, 38.55 | 0.775 | 36.690 | 84.82 |
| 21 | log1p+L2 clip=None | lightgbm | 36.806 | 85.04 | 31.20, 40.14, 39.08 | 1.100 | 36.748 | 84.96 |
| 22 | log1p+L2 clip=0.95 | lightgbm | 36.772 | 84.97 | 31.17, 40.10, 39.05 | 1.125 | 36.702 | 84.86 |
| 23 | tweedie1.9 hl=90 | lightgbm | 36.770 | 84.97 | 31.20, 40.18, 38.92 | 0.900 | 36.709 | 84.79 |
| 24 | tweedie1.9 hl=180 | lightgbm | 36.712 | 84.89 | 31.46, 39.87, 38.80 | 0.875 | 36.597 | 84.57 |
| 25 | tweedie1.9 hl=365 | lightgbm | 36.777 | 85.11 | 31.89, 39.74, 38.69 | 0.850 | 36.626 | 84.66 |
| 26 | tweedie1.9 closed_w=0 | lightgbm | 37.105 | 85.93 | 32.53, 39.87, 38.91 | 0.775 | 36.703 | 84.84 |
| 27 | tweedie1.9 drop_closed | lightgbm | 37.046 | 85.77 | 32.34, 39.83, 38.97 | 0.800 | 36.740 | 84.93 |
| 28 | regression_l1 hl=180 | lightgbm | 37.091 | 85.85 | 32.26, 40.39, 38.62 | 0.775 | 36.711 | 84.84 |
| 29 | regression_l1 hl=365 | lightgbm | 36.859 | 85.29 | 31.95, 40.10, 38.53 | 0.825 | 36.615 | 84.62 |
| 30 | regression_l1 drop_closed | lightgbm | 37.354 | 86.59 | 33.22, 40.30, 38.55 | 0.725 | 36.733 | 84.94 |
| 31 | optuna[tw19_hl180] t0 | lightgbm | 36.713 | 84.89 | 31.44, 39.83, 38.86 | 0.850 | 36.564 | 84.48 |
| 32 | optuna[tw19_hl180] t1 | lightgbm | 38.024 | 88.13 | 33.70, 40.92, 39.45 | 0.700 | 37.196 | 86.03 |
| 33 | optuna[tw19_hl180] t2 | lightgbm | 37.166 | 86.00 | 32.18, 40.35, 38.96 | 0.725 | 36.554 | 84.44 |
| 34 | optuna[tw19_hl180] t3 | lightgbm | 38.433 | 89.05 | 33.94, 41.34, 40.02 | 0.625 | 36.827 | 85.08 |
| 35 | optuna[tw19_hl180] t4 | lightgbm | 37.561 | 86.93 | 32.61, 40.96, 39.12 | 0.700 | 36.711 | 84.77 |
| 36 | optuna[tw19_hl180] t5 | lightgbm | 36.744 | 84.97 | 31.53, 39.83, 38.88 | 0.850 | 36.606 | 84.59 |
| 37 | optuna[tw19_hl180] t6 | lightgbm | 37.851 | 87.69 | 33.35, 41.00, 39.20 | 0.675 | 36.848 | 85.13 |
| 38 | optuna[tw19_hl180] t7 | lightgbm | 40.656 | 94.40 | 36.97, 43.55, 41.45 | 0.600 | 37.101 | 85.75 |
| 39 | optuna[tw19_hl180] t8 | lightgbm | 39.058 | 90.54 | 34.70, 41.86, 40.61 | 0.600 | 36.937 | 85.31 |
| 40 | optuna[tw19_hl180] t9 | lightgbm | 36.986 | 85.54 | 31.78, 39.98, 39.19 | 0.800 | 36.716 | 84.81 |
| 41 | optuna[tw19_hl180] t10 | lightgbm | 39.075 | 90.66 | 35.16, 41.73, 40.33 | 0.600 | 36.800 | 85.03 |
| 42 | optuna[tw19_hl180] t11 | lightgbm | 36.781 | 85.06 | 31.59, 39.96, 38.80 | 0.850 | 36.602 | 84.58 |
| 43 | optuna[tw19_hl180] t12 | lightgbm | 36.999 | 85.57 | 31.82, 40.18, 39.00 | 0.775 | 36.592 | 84.53 |
| 44 | optuna[tw19_hl180] t13 | lightgbm | 37.186 | 86.02 | 32.08, 40.39, 39.09 | 0.750 | 36.619 | 84.60 |
| 45 | xgb tweedie1.5 (mevcut ayar) | xgboost | 37.771 | 87.47 | 33.10, 40.56, 39.66 | 0.725 | 37.134 | 85.83 |
| 46 | xgb tweedie1.9 hl=180 | xgboost | 37.622 | 87.12 | 32.91, 40.41, 39.54 | 0.750 | 37.035 | 85.59 |
| 47 | xgb absoluteerror hl=180 | xgboost | 37.577 | 87.05 | 33.12, 40.99, 38.62 | 0.725 | 36.822 | 85.13 |
| 48 | xgb tweedie1.9 hl=180 d6 lr.03 n1000 mcw5 | xgboost | 37.854 | 87.72 | 33.45, 40.59, 39.53 | 0.675 | 36.779 | 84.98 |

## (b) Seçilen konfigürasyonlar (`best_config.yaml`)

### LightGBM (son seçim)

- **objective**: `tweedie`, `tweedie_variance_power=1.9`
- **params**:
  ```python
  {"objective": "tweedie", "tweedie_variance_power": 1.9, "n_estimators": 1000, "learning_rate": 0.02,
   "num_leaves": 127, "min_child_samples": 10, "colsample_bytree": 0.5, "subsample": 0.8,
   "subsample_freq": 1, "reg_lambda": 1.0, "reg_alpha": 0.001, "min_split_gain": 0.0, "max_bin": 255,
   "verbose": -1, "n_jobs": 1}
  ```
- **Hedef kırpma**: ürün bazında %99 kantil (yalnızca eğitim hedefi)
- **Ağırlık fonksiyonu**: `w = 0.5 ** ((train["date"].max() - train["date"]).dt.days / 180)`;
  kapalı günler ağırlık 1 ile eğitimde kalır (`common.make_weight(half_life=180)`)
- **Ölçek katsayısı**: 0.85 → tahmin = `clip(pred, 0) * is_open * 0.85`

`harness.fit_predict_lgbm(feat, cut, h, params=..., clip_q=0.99, sample_weight=make_weight(half_life=180))`
ile birebir aynı sonuç alınır; ölçek ayrıca çarpılır.

### XGBoost (ensemble ajanı için)

`reg:tweedie`, power 1.9, `n_estimators=1000, learning_rate=0.03, max_depth=6, min_child_weight=5,
subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0`, kırpma 0.99, yarı ömür 180 gün, ölçek 0.675
→ val MAE 36.779 (ölçeksiz 37.854), WAPE 84.98. Not: ölçek 0.675 oldukça agresif; ensemble'da ham
tahminler birleştirilip ölçek birleşik tahmin üzerinde val'de yeniden seçilmeli.

## (c) Seçilen LightGBM'in val ve test sonuçları

Test bir kez, sabit ölçek 0.85 ile çalıştırıldı (testte ölçek taraması yapılmadı).

| Bölüm | MAE | WAPE | Kat MAE | MAE (ölçeksiz) | WAPE (ölçeksiz) | Kat MAE (ölçeksiz) |
|---|---|---|---|---|---|---|
| val  | **36.564** | 84.48 | 30.94, 39.88, 38.87 | 36.713 | 84.89 | 31.44, 39.83, 38.86 |
| test | **42.678** | 79.57 | 37.41, 46.25, 44.37 | 42.598 | 79.47 | 37.56, 46.56, 43.67 |

Val'de referansa göre (37.12) iyileşme: ölçekli −0.56 MAE (%1.5), ölçeksiz −0.41. Testte ölçek katsayısı
**yararlı olmadı** (42.68 vs ölçeksiz 42.60; 3. katta zararlı) — sonbahar/Noel öncesi talep artışında
aşağı ölçekleme ters etki yapıyor. Bu, ölçeğin val'e özgü bir seviye kayması düzeltmesi olduğunu gösteriyor;
kural gereği teste bakıp geri dönülmedi, ancak üretimde ölçeksiz (s=1.0) kullanım veya ölçeği kayan
pencerede yeniden tahmin etmek daha güvenli olabilir. Mevcut final modelin test MAE'si bu ajan tarafından
(kural 1 gereği) ölçülmedi; karşılaştırma için ana oturumun referans test değeri kullanılmalı.
