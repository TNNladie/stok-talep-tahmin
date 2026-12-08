# Ajan C — Topluluk (Ensemble) & Son İşlem: Sonuçlar

Tüm seçimler yalnızca **doğrulama katlarında** (kesim: 2011-06-24, 07-22, 08-19) yapıldı. Öznitelik seti,
kayıp fonksiyonu ve ayarlı parametreler (configs/tuned_params.yaml) değiştirilmedi. `split="test"` yalnızca
seçilen tek son yöntem için, en sonda, bir kez çalıştırıldı.

## Yöntem

* `members.py`: her üyenin kat bazlı tahminleri, harness.evaluate ile birebir aynı düzenekle (aynı hist/fut
  ayrımı, gelecek qty gizli) üretildi ve `cache/{split}_{üye}.parquet` olarak önbelleğe alındı. Kontrol:
  `lgbm_s42` = mevcut final LightGBM → val MAE 37.123, `ma28` → 48.195 (verilen değerlerle aynı).
* Üyeler: LightGBM Tweedie 5 tohum (`random_state` 42, 1, 2, 3, 4) ve bunların ortalaması `bag3`/`bag5`, XGBoost Tweedie,
  LightGBM `quantile` α=0.5 (`q50`) ve `regression_l1` (`L1`) (kayıp değiştirilmedi, bunlar yalnızca harmana ek üye),
  MA-28 (harness ile aynı), `ma28_open` (son 28 **açık** günün ortalaması × is_open),
  `med28_open` (son 28 açık günün **medyanı** × is_open).
* `blend.py`: harmanlar yalnızca önbellekten hesaplandı. Ağırlık ızgarası simpleks, adım 0.1; global ölçek 0.50–1.20, adım 0.05.
  Amaç: **3 doğrulama katının ortalama MAE'si** (katlar arası seçim). Harman sonucu × is_open.
* Aşırı uyumu ölçmek için her ailenin parametreleri ayrıca **LOFO** ile seçildi: 2 katta seçilip dışarıda kalan
  3. katta ölçüldü (iç içe, dürüst tahmin). İstiflemede de kat k'nın meta katsayıları yalnızca diğer 2 kattan öğrenildi.
  **Son yöntem seçim ölçütü: en düşük LOFO MAE.**
* Segment ölçeğinde segmentler (Syntetos–Boylan, `src/evaluation/segments.py`) her kat için yalnızca kesim öncesi
  geçmişten hesaplandı (sızıntı yok).
* İstifleme: negatif olmayan katsayılı, sabitsiz doğrusal meta-model, mutlak hata (LAD) ile `linprog` kullanılarak çözüldü.

## (a) Tüm yöntemler — doğrulama MAE / WAPE

"val MAE": parametreler 3 katta seçilip aynı katlarda ölçüldü (iyimser). "LOFO MAE": iç içe tahmin (tekil
üyelerde seçilecek parametre olmadığı için "—", val MAE ile aynıdır). Referans: mevcut LightGBM = 37.123.

| # | Yöntem | val MAE | val WAPE | LOFO MAE | Kat MAE (06-24, 07-22, 08-19) | Seçilen parametre |
|---|---|---|---|---|---|---|
| 0 | tekil: lgbm_s42 | 37.123 | 85.95 | — | 32.432 / 40.058 / 38.878 | - |
| 1 | tekil: lgbm_s1 | 37.063 | 85.83 | — | 32.482 / 39.805 / 38.902 | - |
| 2 | tekil: lgbm_s2 | 37.100 | 85.92 | — | 32.526 / 39.923 / 38.849 | - |
| 3 | tekil: lgbm_s3 | 37.103 | 85.90 | — | 32.374 / 39.956 / 38.977 | - |
| 4 | tekil: lgbm_s4 | 37.195 | 86.13 | — | 32.562 / 40.07 / 38.952 | - |
| 5 | tekil: xgb | 37.771 | 87.47 | — | 33.097 / 40.556 / 39.66 | - |
| 6 | tekil: lgbm_q50 | 37.046 | 85.80 | — | 32.534 / 40.16 / 38.444 | - |
| 7 | tekil: lgbm_l1 | 37.016 | 85.72 | — | 32.412 / 40.153 / 38.482 | - |
| 8 | tekil: ma28 | 48.195 | 111.36 | — | 40.712 / 49.691 / 54.182 | - |
| 9 | tekil: ma28_open | 45.705 | 106.36 | — | 42.767 / 46.067 / 48.281 | - |
| 10 | tekil: med28_open | 36.847 | 85.18 | — | 31.489 / 40.376 / 38.674 | - |
| 11 | tekil: lgbm_bag3 | 37.014 | 85.71 | — | 32.37 / 39.869 / 38.804 | - |
| 12 | tekil: lgbm_bag5 | 37.015 | 85.70 | — | 32.343 / 39.864 / 38.837 | - |
| 13 | bag5 + XGB 50/50 (sabit) | 37.280 | 86.32 | 37.280 | 32.582 / 40.084 / 39.176 | lgbm_bag5=0.50, xgb=0.50 |
| 14 | lgbm_s42 + XGB 50/50 (sabit) | 37.317 | 86.41 | 37.317 | 32.614 / 40.157 / 39.179 | lgbm_s42=0.50, xgb=0.50 |
| 15 | bag5 + XGB + MA28 esit (sabit) | 37.919 | 87.76 | 37.919 | 32.938 / 40.852 / 39.967 | lgbm_bag5=0.33, xgb=0.33, ma28=0.33 |
| 16 | bag5 + XGB (agirlik) | 37.015 | 85.70 | 37.015 | 32.343 / 39.864 / 38.837 | lgbm_bag5=1.0; olcek=1.00 |
| 17 | bag5 + XGB + MA28 (agirlik) | 37.015 | 85.70 | 37.015 | 32.343 / 39.864 / 38.837 | lgbm_bag5=1.0; olcek=1.00 |
| 18 | bag5 + XGB + MA28open (agirlik) | 37.015 | 85.70 | 37.015 | 32.343 / 39.864 / 38.837 | lgbm_bag5=1.0; olcek=1.00 |
| 19 | bag5 + q50 (agirlik) | 36.905 | 85.46 | 36.961 | 32.3 / 39.879 / 38.535 | lgbm_bag5=0.6, lgbm_q50=0.4; olcek=1.00 |
| 20 | bag5 + med28open (agirlik) | 36.521 | 84.46 | 36.624 | 31.38 / 39.924 / 38.26 | lgbm_bag5=0.4, med28_open=0.6; olcek=1.00 |
| 21 | lgbm_s42 x olcek | 36.735 | 84.92 | 36.924 | 31.363 / 39.972 / 38.87 | lgbm_s42=1.0; olcek=0.80 |
| 22 | bag5 x olcek | 36.679 | 84.79 | 36.878 | 31.277 / 39.871 / 38.889 | lgbm_bag5=1.0; olcek=0.80 |
| 23 | XGB x olcek | 37.137 | 85.85 | 37.252 | 31.677 / 40.227 / 39.508 | xgb=1.0; olcek=0.75 |
| 24 | q50 x olcek | 36.673 | 84.80 | 36.955 | 31.41 / 40.057 / 38.553 | lgbm_q50=1.0; olcek=0.80 |
| 25 | bag5 + XGB (agirlik) x olcek | 36.679 | 84.79 | 36.878 | 31.277 / 39.871 / 38.889 | lgbm_bag5=1.0; olcek=0.80 |
| 26 | bag5 + XGB + MA28 (agirlik) x olcek | 36.646 | 84.68 | 36.913 | 31.093 / 39.994 / 38.852 | lgbm_bag5=0.9, ma28=0.1; olcek=0.75 |
| 27 | bag5 + XGB + MA28open (agirlik) x olcek | 36.666 | 84.74 | 36.917 | 31.211 / 39.966 / 38.821 | lgbm_bag5=0.9, ma28_open=0.1; olcek=0.75 |
| 28 | bag5 + q50 (agirlik) x olcek | 36.580 | 84.56 | 36.840 | 31.236 / 39.899 / 38.605 | lgbm_bag5=0.5, lgbm_q50=0.5; olcek=0.80 |
| 29 | bag5 + L1 (agirlik) x olcek | 36.570 | 84.54 | 36.805 | 31.214 / 39.887 / 38.609 | lgbm_bag5=0.5, lgbm_l1=0.5; olcek=0.80 |
| 30 | bag5 + med28open (agirlik) x olcek | 36.437 | 84.23 | 36.709 | 31.091 / 39.871 / 38.349 | lgbm_bag5=0.5, med28_open=0.5; olcek=0.90 |
| 31 | bag5 + q50 + med28open (agirlik) x olcek | 36.425 | 84.20 | 36.703 | 31.096 / 39.901 / 38.278 | lgbm_bag5=0.3, lgbm_q50=0.2, med28_open=0.5; olcek=0.90 |
| 32 | bag5 + XGB + q50 + med28open (agirlik) x olcek | 36.425 | 84.20 | 36.703 | 31.096 / 39.901 / 38.278 | lgbm_bag5=0.3, lgbm_q50=0.2, med28_open=0.5; olcek=0.90 |
| 33 | bag5 + XGB + q50 + MA28open + med28open x olcek | 36.425 | 84.20 | 36.703 | 31.096 / 39.901 / 38.278 | lgbm_bag5=0.3, lgbm_q50=0.2, med28_open=0.5; olcek=0.90 |
| 34 | bag5 x segment olcegi | 36.657 | 84.74 | 36.948 | 31.262 / 39.8 / 38.91 | agirlik sabit; erratic=0.80, lumpy=0.65 |
| 35 | bag5 + med28open (agirlik) x segment olcegi | 36.423 | 84.20 | 36.640 | 31.131 / 39.816 / 38.322 | lgbm_bag5=0.4, med28_open=0.6; segment olcegi: erratic=0.95, lumpy=0.75 |
| 36 | Istif (LAD, >=0): bag5, XGB, q50, MA28open, med28open | 36.421 | 84.18 | 36.670 | 31.047 / 39.891 / 38.324 | lgbm_bag5=0.311, xgb=0.000, lgbm_q50=0.164, ma28_open=0.000, med28_open=0.401 |
| 37 | Istif (LAD, >=0): bag5, XGB, MA28 | 36.643 | 84.68 | 36.910 | 31.149 / 39.955 / 38.826 | lgbm_bag5=0.701, xgb=0.000, ma28=0.070 |

Ağırlık duyarlılığı (bag5 + med28open, ölçeksiz; `sensitivity_med28open.csv`):

| w(med28open) | 0.0 | 0.2 | 0.4 | 0.5 | **0.6** | 0.7 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| val MAE | 37.015 | 36.725 | 36.565 | 36.530 | **36.521** | 36.541 | 36.602 | 36.847 |

Eğri 0.4–0.7 aralığında düz, yani seçim keskin bir optimuma bağlı değil.

### Bulgular
1. **Tohum torbalama (seed bagging)**: 5 tohum 37.123 → 37.015 (−0.11). Küçük ama kendi başına güvenli bir kazanç; 3 tohum da yeterli (37.014).
2. **XGBoost katkı vermiyor**: tek başına 37.771. Izgara her harmanda XGB'ye 0 ağırlık verdi. Sabit 50/50 harman MAE'yi kötüleştiriyor (37.280).
3. **MA-28 / açık-gün ortalaması** harmana en fazla 0.1 ağırlıkla giriyor, LOFO'da kazanç yok (36.91 civarı).
4. **Global ölçek** (0.80) tek başına val'de belirgin kazanç sağlıyor (bag5: 37.015 → 36.679), ancak LOFO'da kazancın bir kısmı kayboluyor (36.878).
   Bu, "Tweedie ortalamayı tahmin ediyor, MAE ise medyanı ödüllendiriyor" yorumunu doğruluyor.
5. **En güçlü çeşitlilik kaynağı medyan tabanlı tahmin.** Basit `med28_open` baseline'ı tek başına LightGBM'i geçiyor (36.847).
   Medyan-hedefli LightGBM (`q50`/`L1`) de yaklaşık 37.0'da kalıyor. Toptan sipariş sıçramaları ortalamayı yukarı çekiyor; medyan bunlardan etkilenmiyor.
6. **Segment ölçeği** (erratic 0.80, lumpy 0.65) global ölçeğe göre LOFO'da daha kötü (36.948 / 36.878). Aşırı uyum işareti olduğu için seçilmedi.
7. **İstifleme (LAD)**: LOFO 36.670. İyi bir sonuç, ama 5 serbest katsayıyla en basit 1 parametreli harmandan (36.624) daha iyi değil.

## (b) Seçilen son yöntem

**`0.4 × LightGBM-bag5 + 0.6 × med28_open`, ölçek 1.0, × is_open** (`best_ensemble.yaml`)

* `lgbm_bag5`: ayarlı LightGBM (Tweedie, mevcut öznitelikler), random_state ∈ {42, 1, 2, 3, 4} tahminlerinin ortalaması.
* `med28_open`: her ürün için kesim tarihine kadarki son 28 açık günün qty medyanı, 28 günlük ufka sabit.
* Global ölçek 1.0, segment ölçeği yok.
* Seçim gerekçesi: LOFO MAE en düşük olan aile bu (36.624). Tek serbest parametresi var ve ağırlık duyarlılığı düz.
  Ölçekli varyant (0.5/0.5 × 0.90) val'de biraz daha iyiydi (36.437), ancak LOFO'da daha kötüydü (36.709).

## (c) Seçilen yöntemin val ve test sonuçları (`final.py`)

| Yöntem | Split | MAE | WAPE | Kat MAE |
|---|---|---|---|---|
| Referans: mevcut LightGBM (`lgbm_s42`) | val | 37.123 | 85.95 | 32.432 / 40.058 / 38.878 |
| **Seçilen: 0.4·bag5 + 0.6·med28open** | val | **36.521** | **84.46** | 31.380 / 39.924 / 38.260 |
| Referans: mevcut LightGBM (`lgbm_s42`) | test | 42.727 | 79.83 | 38.466 / 46.861 / 42.855 |
| **Seçilen: 0.4·bag5 + 0.6·med28open** | test | **41.869** | **78.15** | 37.203 / 45.957 / 42.446 |

Test katları: 2011-09-16, 10-14, 11-11. Seçilen yöntem test MAE'yi **−0.858 (−2.0%)**, WAPE'yi −1.68 puan düşürüyor
ve **3 test katının üçünde de** referanstan daha iyi. Val'deki kazanç −0.60 (LOFO tahmini −0.50) idi; test kazancı bununla tutarlı.

Bağlam için (seçimde kullanılmadı): bileşenlerin test MAE'si bag5 42.590, med28_open 42.569. Harman, iki bileşenin de
tek başına olduğundan daha iyi.

## Notlar ve sınırlar
* Kazançlar mutlak olarak küçük (~%1.5–2). Talep çok düzensiz ve hatanın büyük kısmı tahmin edilemeyen toptan siparişlerden geliyor.
* Yalnızca 3 doğrulama katı var. LOFO tahminleri de 3 kata dayanıyor ve ailenin LOFO'ya göre seçilmesi de küçük bir iyimserlik içeriyor.
* Diğer ajanlar öznitelik/kayıp tarafında iyileştirme yaparsa, aynı `members.py` + `blend.py` hattı yeni modelin
  önbelleğiyle yeniden çalıştırılmalı. Medyan baseline ağırlığı (0.6) muhtemelen düşer.
* Kapalı günler: tüm harmanlar × is_open (mağaza takvimi biliniyor kabul edilir, harness ile tutarlı).

## Dosyalar
* `members.py` — üye tahminlerini üretir/önbelleğe alır (`cache/`)
* `blend.py` — harman/ölçek/segment/istifleme analizi → `val_results.csv`, `sensitivity_med28open.csv`
* `final.py` — seçilen yöntemin val + test değerlendirmesi → `final_preds_val.parquet`, `final_preds_test.parquet`
* `best_ensemble.yaml` — seçilen yöntem
