# r2_a1: Ufuk kovalı (horizon-bucketed) doğrudan tahmin

## Sonuç (özet)
Fikir val MAE'yi düşürmedi. Hiçbir kovalı varyant mevcut final'i (val MAE 36.262) geçemedi. Kova sayısı arttıkça MAE hafifçe kötüleşti. Yakın günler için daha taze gecikme/ortalama kullanmak bu veride işe yaramıyor. Tek-kova (S=28) yeniden üretimi mevcut finale çok yakın (36.311, tek tohum).

## Sızıntı testi (leak_test.py)
- Kod içinde assert: kova üst sınırı <= kaydırma S, eğitim tarihi <= kesim, test satırlarının gün indeksi kovanın aralığında.
- Ampirik: her val kesimi ve her kova için, kesim sonrası qty'si NaN yapılan tablodan hesaplanan öznitelikler, gerçek qty'li tablodan hesaplananlarla birebir eşit (np.allclose, 12/12 kombinasyon True). Price, evaluate() gibi kesim sonrası NaN verildi. Negatif kontrol: S=6 ile h<=7 satırları farklı çıktı (sızıntı yakalanıyor).
- Not: `price_rel`, price'ın tüm tablo ortalamasıyla normalize edilir. Kesim sonrası price gerçek verilirse fark çıkar. evaluate() price'ı NaN verdiği için pratikte sorun yok, ama canlı kullanımda gelecekteki price NaN olmalı.

## Val deneyleri (3 kesim; tek tohum 42, n_jobs=1; Tweedie 1.9, yarı ömür 180, kırpma 0.99 aksi belirtilmedikçe)
| Varyant | Harman | MAE | WAPE | Bias | WAPE_28g |
|---|---|---|---|---|---|
| Referans: mevcut final (5 tohum) | 0.6/0.4 | 36.262 | 83.78 | 0.414 | 59.02 |
| Referans: MA-28 | - | 48.195 | - | 0.922 | 39.30 |
| K1 tek kova S=28 | ham | 36.595 | 84.55 | 0.396 | 61.07 |
| K1 | harman | 36.311 | 83.90 | 0.410 | 59.45 |
| B2 (1-14 S14, 15-28 S28) | ham | 36.708 | 84.78 | 0.376 | 62.70 |
| B2 | harman | 36.378 | 84.04 | 0.399 | 60.44 |
| B4 (7,14,21,28) | ham | 36.741 | 84.87 | 0.393 | 61.19 |
| B4 | harman | 36.390 | 84.08 | 0.408 | 59.48 |
| B7 (4 günlük 7 kova) | ham | 37.102 | 85.66 | 0.400 | 60.40 |
| B7 | harman | 36.601 | 84.55 | 0.413 | 59.03 |
| B4, Tweedie 1.5 | ham | 37.014 | 85.58 | 0.485 | 53.12 |
| B4, Tweedie 1.5 | harman | 36.609 | 84.64 | 0.464 | 54.49 |
| K1, Tweedie 1.5 | ham | 36.904 | 85.37 | 0.489 | 53.08 |
| K1, Tweedie 1.5 | harman | 36.551 | 84.52 | 0.466 | 54.48 |
| B4, zaman ağırlığı yok | ham | 36.770 | 85.02 | 0.452 | 56.13 |
| B4, zaman ağırlığı yok | harman | 36.394 | 84.14 | 0.444 | 56.33 |
| B4, hedef kırpma yok | ham | 36.669 | 84.68 | 0.400 | 60.54 |
| B4, hedef kırpma yok | harman | 36.353 | 83.99 | 0.413 | 59.05 |

"7 günlük 4 kova" = B4 (7 günlük kovalar); ek olarak 4 günlük 7 kova (B7) denendi.

Gözlemler:
- Kovalama MAE'yi iyileştirmedi (K1 36.311 -> B2 36.378 -> B4 36.390 -> B7 36.601). Kova başına eğitim verisi aynı, ama model sayısı ve gürültü artıyor. Güçlü sinyal geçen yıl (yoy) ve uzun pencere özniteliklerinde, son 1-3 haftalık bilgi toptan sipariş gürültüsü.
- Harman her varyantta MAE'yi ~0.35-0.5 düşürüyor ve WAPE_28g'yi ~2 puan iyileştiriyor.
- Tweedie 1.5: seviye yükseliyor (Bias 0.41 -> 0.46-0.49) ve WAPE_28g belirgin iyileşiyor (59 -> 54.5 harmanlı, 53 ham), ama MAE +0.2-0.3 kötüleşiyor. Bu etki kovalamadan bağımsız (K1 ile de aynı). Stok kararı (WAPE_28g) öncelikliyse ayrıca değerlendirilmeye değer.
- Zaman ağırlığı kaldırılırsa Bias 0.44'e, WAPE_28g 56'ya iyileşir, MAE yaklaşık aynı (+0.004). Yani ağırlık MAE için nötr, 28g ölçütü için zararlı görünüyor.
- Hedef kırpma kaldırmak B4'te MAE'yi 0.037 düşürdü (gürültü sınırında).

## Seçilen varyant
B4 (kovalar 1-7/8-14/15-21/22-28, S=7/14/21/28), Tweedie 1.9, yarı ömür 180, hedef kırpma yok, 3 tohum (42,1,2), 0.6 LightGBM + 0.4 medyan(28 açık gün), kapalı gün 0. Gerekçe: bu kovalı varyantlar arasında tek tohumda en düşük val MAE (36.353) ve Bias/WAPE_28g referansla aynı (0.413 / 59.05). Fark tohum gürültüsü içinde; seçim fiilen "kovalı fikrin en iyi hali". Kurala göre test yalnızca bu varyant için bir kez çalıştırıldı. Mevcut final'i geçmediği için bu varyantın entegrasyon önerisi YOKTUR.

| Küme | MAE | WAPE | Bias | WAPE_28g | Kat MAE |
|---|---|---|---|---|---|
| Val (3 tohum) | 36.325 | 83.93 | 0.414 | 58.89 | 30.816, 39.919, 38.239 |
| Test (3 tohum) | 41.664 | 77.76 | 0.474 | 53.48 | 36.899, 45.863, 42.230 |

Val: mevcut final'e göre MAE +0.063 (36.325 vs 36.262), Bias eşit, WAPE_28g 0.13 puan iyi: kayda değer fark yok. Test'te mevcut final bu görevde çalıştırılmadığı için karşılaştırma yapılmadı.

## Dosyalar
- model.py: `predict(df, cut, horizon)`; sabitler dosya başında (SHIFTS, TWEEDIE_POWER, SEEDS, HALF_LIFE, CLIP_Q, MEDIAN_WEIGHT)
- leak_test.py, run_exp.py, run_final.py, exp_log.jsonl, run1-3.log
- test_preds.parquet: item_id, date, qty, pred, fold
