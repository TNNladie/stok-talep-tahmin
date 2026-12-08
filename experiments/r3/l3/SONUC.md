# l3: Ortalama-yansız aşağıdan-yukarı model — sezon öznitelikleri + veri artırma (yalnız dev, 6 kat)

Kod: `lib.py` (öznitelik/eğitim/kalibrasyon), `run.py` (keşif), `model.py` (son modeller), `final.py` (son ölçüm + sızıntı testi). Ham sonuçlar: `out/results.jsonl`, `out/preds_*.parquet`; son model dev tahminleri: `dev_preds.parquet`.
`test` ÇALIŞTIRILMADI. n_jobs=1, tek tohum (42), 19 dev değerlendirmesi (+1 son doğrulama), n_estimators 400, Poisson/Tweedie LightGBM.
Özniteliklerin hepsi (hedef t, sanal kesim c' = t−hh) için hesaplanır; gerçek tahminde c' = kesim. Eğitim yalnız açık günlerde, zaman yarı ömrü 180 gün.

## Sonuç tablosu (dev, 6 kat; Bias hedefi 0.90–1.10, WAPE_28g ≤ 30, WEEK_STORE ≤ 22 [harness: 15])
| Model | Bias (tüm / q4 / summer) | WAPE_28g (tüm / q4 / summer) | WEEK_STORE (tüm / q4 / summer) | MAE | sn |
|---|---|---|---|---|---|
| ma28 (ref) | 0.939 / 0.900 / 0.978 | 43.2 / 43.1 / 43.2 | 21.3 / 20.1 / 22.5 | 59.9 | – |
| ensemble_total (ref) | 0.678 / 0.662 / 0.695 | 41.0 / 43.9 / 38.0 | 33.6 / 35.2 / 31.9 | 52.2 | 200 |
| ensemble (ref, günlük) | 0.409 | 59.8 | 59.1 | 49.15 | 194 |
| **l3 TOPLAM (seçilen: Poisson, top150 w×5, blok-bootstrap×3, ürün öznitelikleri)** | **0.834 / 0.801 / 0.867** | **39.4 / 45.4 / 33.5** | **22.9 / 23.2 / 22.5** | 56.0 | 37 |
| l3 aynı + mağaza sezon öznitelikleri | 0.808 / 0.736 / 0.881 | 39.5 / 44.8 / 34.2 | 25.5 / 28.7 / 22.3 | 54.9 | 50 |
| l3 GÜNLÜK varyant (Tweedie 1.9 + 0.4 medyan) | 0.519 | 51.0 | 48.1 | **49.55** | 7 |

goal_check (seçilen toplam model): tüm Bias 0.834 ✘ (0.90–1.10), WAPE_28g 39.4 ✘ (≤30), WEEK_STORE 22.9 (≤22 hedefinde ✘ çok yakın; harness ≤15 ✘), MAE 56.0 ✘; q4 Bias 0.801 ✘; summer Bias 0.867 ✘ (0.90'a yakın), WAPE_28g 33.5 ✘. **Hiçbir Bias hedefi (q4 veya summer) tutmadı; WAPE_28g ≤ 30 tutmadı.** Seçilen model ensemble_total'dan her ölçütte iyi (Bias 0.68→0.83, WAPE_28g 41.0→39.4, WEEK_STORE 33.6→22.9) ve ma28'den WAPE_28g'de iyi (43.2→39.4), Bias'ta ve WEEK_STORE'da (21.3) hâlâ ma28'in gerisinde/yanında.
Günlük MAE işaretli varyant: `predict_daily_variant` MAE 49.55 (ensemble 49.15'ten +0.4, "çok kötüleşmedi"), ama Bias 0.52.

## Tüm denemeler (dev, tek tohum)
| Ad | Ne | Bias | WAPE_28g | WEEK_STORE | MAE |
|---|---|---|---|---|---|
| S0_item | Poisson, yalnız ürün öznitelikleri, top50, hh=28 | 0.873 | 41.8 | 26.2 | 57.8 |
| S0_store | + mağaza sezon öznitelikleri | 0.861 | 42.3 | 26.9 | 57.5 |
| S0_tw12 / _clip | Tweedie 1.2 (kırpmasız / %99.9) | 0.744 / 0.743 | 43.5 / 43.3 | 30.1 / 30.1 | 54.8 |
| S0_rf | Random Forest (150 ağaç, MSE) | 1.041 | 45.9 | 28.0 | 63.0 |
| S0_fclip | öznitelik qty'sini %99 kırp | 0.871 | 42.8 | 27.4 | 58.4 |
| N150_w5 / N300_w3 | daha çok ürün (a) | 0.858 / 0.854 | 41.4 / 42.6 | 28.2 / 28.9 | 57.1 / 57.4 |
| ST4 / ST4_fclip | çoklu kesim hh∈{7,14,21,28}, tahmin hh=t−kesim (b) | 0.981 / 0.950 | 48.4 / 46.2 | 36.8 / 34.7 | 61.7 / 61.1 |
| SEED3 | 3 tohum ortalaması (kontrol) | 0.854 | 42.4 | 26.7 | 57.2 |
| BOOT3 | haftalık blok bootstrap ×3 (c) | 0.821 | 40.4 | 24.5 | 55.5 |
| BOOT3+cal2 / +cal1 | geriye dönük kalibrasyon (4) | 0.963 / 0.992 | 46.8 / 47.9 | 30.6 / 28.8 | 61.3 / 62.4 |
| BOOT3_item | BOOT3, mağaza öznitelikleri kapalı | 0.843 | 40.0 | 22.8 | 56.6 |
| BOOT3_N150, BOOT3_item_N150 | BOOT3 + top150 w×5 (mağaza açık / kapalı) | 0.808 / 0.834 | 39.5 / 39.4 | 25.5 / 22.9 | 54.9 / 56.0 |

## Her tekniğin katkısı (dürüst)
- **Poisson vs Tweedie 1.2**: Poisson Bias'ı 0.74 → 0.87 yükseltti (WAPE_28g 43.5 → 41.8). Kırpma (%99.9) etkisiz. **RF**: Bias 1.04 (sezonda en yüksek) ama WAPE_28g 45.9, MAE 63.0, 65 sn; kat Bias'ları çok oynak (0.74–1.51); seçilmedi.
- **Mağaza sezon öznitelikleri: kazandırmadı.** top50'de Bias 0.873→0.861, WAPE_28g 41.8→42.3, WEEK 26.2→26.9; bootstrap ile de WEEK 22.8→24.5/25.5 kötüleşti. Nedeni: dev katlarında geçen yıl verisi yalnız yaz katlarında var (2010 başı eksik), yaz kesimlerinde hedef pencere Q4 rampasını içermiyor; Q4 2010 katlarında öznitelikler NaN. Q4 2011 test katlarında yararlı olup olmadığı dev'de ÖLÇÜLEMEZ (kanıt yok, "işe yaramaz" da denemez); kapalı bırakıldı, `predict_store_features` ile açılabilir.
- **(a) Daha çok ürün**: top150 ×5 → Bias ≈ aynı (0.858), WAPE_28g 41.8 → 41.4 (gürültü içi), WEEK kötü (28.2). top300 ×3: Bias 0.854, WAPE_28g 42.6 (yardımcı olmadı; r2_a3'teki 0.41→0.60 sıçraması bu mimaride yok çünkü Poisson ve ürün öznitelikleri Bias'ı zaten 0.87'ye çıkarıyor). Bootstrap ile birlikte top150: WAPE_28g 40.0→39.4, WEEK 22.8→22.9, Bias 0.843→0.834: ihmal edilebilir kazanç (tek tohum gürültüsü ~±0.5). Seçildi çünkü en düşük WAPE_28g ve q4 en iyi, ama ucuz tercih BOOT3_item (top50, 16 sn) neredeyse aynı.
- **(b) Çoklu kesim istifleme: zarar verdi.** Bias 0.98'e çıktı ama WAPE_28g 48.4, WEEK 36.8 (Q4 2010 kat 3'te Bias 1.63 aşırı tahmin): taze seviye öznitelikleri (m7/m28) toptan sıçramaları izliyor. r2_a1 bulgusuyla uyumlu. Eğitim ~4× büyük (22 sn vs 8 sn).
- **(c) Blok bootstrap**: 3 tohum ortalama kontrolüne (SEED3: 42.4/26.7) göre BOOT3 (40.4/24.5) belirgin iyi → kazanç tohum ortalamasından değil, haftalık blok yeniden ağırlıklandırmasından (Poisson(1) blok sayıları) geliyor; Bias 0.85→0.82 düşüyor ama hata düşüyor. Tek tohumlu keşif; farkın kalıcılığı çok tohumla doğrulanmadı.
- **(4) Kalibrasyon**: Bias'ı 0.82→0.96–0.99'a çıkarıyor ama WAPE_28g 40.4→46.8–47.9, WEEK 24.5→28.8–30.6 (q4'te Bias 1.03–1.08, Q4 2010 kat 3'te 1.5 aşırı). Geçmiş pencere oranı gelecek ufku iyi temsil etmiyor (Q4 rampası, toptan sıçrama). Reddedildi. (Bias ve hata arasında takas: Bias hedefi, hata hedefi pahasına ancak ölçekle sağlanıyor.)

## Sızıntı testi (final.py)
Kesim 2011-07-22'de 50 ürünlük df'te ve top150 tablosunda kesim sonrası qty rastgele 0–5000, price 99 ile bozuldu; `predict`, `predict_store_features`, `predict_daily_variant` çıktıları birebir aynı (max |fark| = 0). Önlemler: top-N tablolarında `qty` kesimden sonra NaN'a maskelenir (`build_panel`), tüm öznitelikler c' ≤ kesim olan tablolara dayanır; geçen yıl pencereleri t−354 ve öncesidir. Kalan, dev'de de var olan sınırlama: top-N ürün seçimi tüm dönem satışına göre (r2_a3 notu).

## Gerekçe ve sonuç
Seçilen toplam çıktı: **Poisson + haftalık blok-bootstrap×3 + top150(50 ürün ×5) + ürün öznitelikleri** (`model.predict`). Dev'de Bias 0.83 (summer 0.87), WAPE_28g 39.4, WEEK_STORE 22.9: ensemble_total'ı her ölçütte geçiyor, ma28'e WAPE_28g'de üstün; ancak Bias ≥ 0.90 ve WAPE_28g ≤ 30 hedefleri tutmadı (gürültü tabanı: toptan siparişler). Günlük MAE için `predict_daily_variant` (MAE 49.55, ensemble 49.15'e yakın). Bu keşif tek tohum, 6 katla; fark < ~1 puan olan karşılaştırmalar (top150, mağaza özniteliği) gürültü içindedir. Kalibrasyon, çoklu kesim ve RF kullanılmamalı.
Süreler (2 çekirdek paylaşımlı): top50 tek fit ~8 sn/6 kat, top150 ~20 sn, top300 28 sn, çoklu kesim 22 sn, RF 65 sn, bootstrap×3 top150 37 sn.
