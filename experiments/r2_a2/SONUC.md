# R2-A2: Fatura-kalemi sinyalleri ve "baz talep + toptan sipariş" ayrıştırması

## Yapılanlar
- `lines.parquet` (78 168 satır): clean.py'nin `clean_online_retail` fonksiyonu içindeki `_match_cancellations` çıktısı yakalanarak (kopyalamadan) üretildi. Ardından clean.py'deki qty>0, price>0, İngiltere ve 50 ürün süzgeçleri uygulandı. Günlük toplamlar `daily.parquet` ile birebir tutuyor (max |fark| = 0, toplam 1 810 042). Müşteri numarası kalemlerin %20'sinde boş; `n_customers` yalnızca dolu olanları sayar.
- Seriler (`model.line_series`): n_lines, n_customers, bulk_qty, base_qty = qty − bulk_qty, avg_line_qty. Toptan eşiği = ürünün date<=kesim kalemlerinin miktar 95. yüzdeliği (kesim başına yeniden hesaplanır), kalem > eşik ise toptandır.
- Öznitelikler (`model.new_features`, 18 sütun, hepsi shift>=28): n_lines, n_customers, bulk_qty, base_qty için lag-28 ile 28/91 gün kayan ortalama; avg_line (kayan Σqty/Σlines); bulk payı; müşteri başına kalem; bulk>0 gün sıklığı.
- Toptan beklentisi (`model.bulk_expectation`): ürün başına son W günün bulk toplamı / penceredeki açık gün sayısı (= P(bulk>0) × ortalama bulk büyüklüğü). Kapalı günlerde 0.
- Ayrıştırma: baz = 0.6×LGBM(hedef=base_qty) + 0.4×açık gün medyanı(base_qty); tahmin = baz + λ·bulk_beklenen.

## Sızıntı testi (`leak_test.py`, `leak_test.log`)
Her val ve test kesimi için öznitelikler iki biçimde hesaplandı: (a) kesim sonrası kalemler yok (NaN), (b) kalemler kesim+28'e kadar mevcut (eşik her ikisinde de yalnızca <=kesim verisinden). Kesim..kesim+28 satırlarında farklar: tüm 6 kesimde max |fark| = 0.0 ve NaN desenleri aynı. Kontrol olarak kesim+29..+40'ta farklar çıkıyor, yani test duyarlı. Sonuç: GEÇTİ. `predict` zaten lines'ı date<=kesim ile süzer.

## Deney tablosu (yalnızca val, kesimler 06-24/07-22/08-19; keşifte 1 tohum)
Referans (5 tohum, görevde verilen): final MAE 36.262, WAPE 83.78, Bias 0.414, WAPE_28g 59.02; MA-28 MAE 48.195, Bias 0.922, WAPE_28g 39.30. MAE sınırı = 37.35.

| Varyant | MAE | WAPE | Bias | WAPE_28g | MAE<=37.35 |
|---|---|---|---|---|---|
| A ref: LGBM(qty, mevcut öznitelik)+medyan, 1 tohum | 36.311 | 83.90 | 0.410 | 59.45 | evet |
| B: + yeni öznitelikler (qty hedefi) | 36.268 | 83.83 | 0.410 | 59.42 | evet |
| A + 0.25·bulk182 | 36.641 | 84.72 | 0.499 | 51.73 | evet |
| A + 0.5·bulk182 | 37.495 | 86.77 | 0.588 | 45.15 | hayır |
| A + 0.75·bulk182 | 38.779 | 89.82 | 0.678 | 41.48 | hayır |
| A + 1.0·bulk182 | 40.419 | 93.71 | 0.767 | 40.80 | hayır |
| D: baz(mevcut öz.) λ=0.25, W=91 | 36.717 | 84.86 | 0.450 | 55.37 | evet |
| D: λ=0.5, W=91 | 37.432 | 86.62 | 0.540 | 48.31 | hayır |
| D: λ=0.75, W=91 | 38.701 | 89.70 | 0.630 | 44.48 | hayır |
| D: λ=1, W=91 | 40.283 | 93.51 | 0.720 | 42.79 | hayır |
| D: λ=0.25, W=182 | 36.657 | 84.70 | 0.449 | 55.61 | evet |
| **D: λ=0.5, W=182** | **37.282** | 86.21 | 0.538 | **48.41** | **evet** |
| D: λ=0.75, W=182 | 38.341 | 88.72 | 0.627 | 42.85 | hayır |
| D: λ=1, W=182 | 39.797 | 92.18 | 0.716 | 40.57 | hayır |
| D: λ=0.25, W=365 | 36.716 | 84.86 | 0.477 | 53.04 | evet |
| D: λ=0.5, W=365 | 37.724 | 87.31 | 0.595 | 44.53 | hayır |
| D: λ=0.75, W=365 | 39.350 | 91.20 | 0.713 | 38.65 | hayır |
| D: λ=1, W=365 | 41.516 | 96.34 | 0.831 | 37.56 | hayır |
| D: λ=0.25, W=avg(91/182/365) | 36.667 | 84.74 | 0.459 | 54.53 | evet |
| D: λ=0.5, W=avg | 37.355 | 86.42 | 0.558 | 46.60 | hayır (0.005 üstü) |
| D: λ=0.75, W=avg | 38.555 | 89.30 | 0.657 | 40.92 | hayır |
| D: λ=1, W=avg | 40.186 | 93.20 | 0.756 | 38.69 | hayır |
| E: baz(+yeni öz.) λ=0, W=182 | 36.529 | 84.39 | 0.356 | 64.65 | evet |
| E: λ=0.5, W=182 | 37.249 | 86.16 | 0.534 | 48.93 | evet |
| E: λ=1, W=182 | 39.716 | 92.02 | 0.716 | 40.94 | hayır |

(D = baz modeli mevcut özniteliklerle, E = baz modeli + yeni öznitelikler. Tam liste: `explore_val.csv`.) Not: D için λ=0 ayrıca koşulmadı; E λ=0, baz hedefinin tek başına toplam seviyeyi yükseltmediğini (Bias 0.356, WAPE_28g 64.65) gösteriyor.

## Seçim kuralı
Val'de MAE <= 37.35 (mevcut final MAE 36.262 × 1.03) şartını sağlayanlar arasından WAPE_28g'si en düşük olan seçilir. MAE sınırı kesin alındı (D avg λ=0.5, 37.355 ile elendi). Seçilen: **D, baz(mevcut öznitelik, hedef=base_qty) + 0.5 × bulk_beklenen(W=182)**. Tek tohumlu keşifte 37.282 / WAPE_28g 48.41; 5 tohumla val'de de doğrulandı (aşağıda), sınırın altında kaldı.

## Seçilen varyant: sonuçlar (5 tohum, `final_eval.py`)
| Küme | Model | MAE | WAPE | Bias | WAPE_28g | Kat MAE |
|---|---|---|---|---|---|---|
| val | Seçilen | 37.279 | 86.20 | 0.539 | 48.34 | 31.933 / 40.740 / 39.163 |
| val | Mevcut final (görev referansı) | 36.262 | 83.78 | 0.414 | 59.02 | - |
| test (tek seferlik) | Seçilen | 42.485 | 79.28 | 0.543 | 49.77 | 37.606 / 46.466 / 43.383 |
| test | Mevcut final (referans, seçime girmedi) | 42.117 | 78.56 | 0.469 | 54.21 | 37.065 / 46.196 / 43.090 |
| test | MA-28 (referans) | 53.821 | 100.57 | 0.925 | 43.17 | 49.004 / 56.764 / 55.694 |

## Dürüst değerlendirme
- Yeni kalem öznitelikleri tek başına işe yaramadı: qty hedefinde MAE 36.311 -> 36.268 (gürültü düzeyi), Bias ve WAPE_28g değişmedi. Baz hedefiyle birlikte kullanınca (E, λ=0) WAPE_28g kötüleşti (64.65), seçilmedi.
- Kazanç ayrıştırmadan ve bulk beklentisinden geliyor. Bu bir MAE-WAPE_28g ödünleşimi: λ arttıkça WAPE_28g ve Bias iyileşir, günlük MAE ve WAPE kötüleşir (günlük MAE zaten medyan tahminini ödüllendirir; toptan miktarı her güne yaymak günlük hatayı artırır).
- Seçilen varyant val'de MAE +%2.8 (36.262 -> 37.279), WAPE_28g 59.02 -> 48.34, Bias 0.414 -> 0.539. Test'te MAE +%0.9 (42.117 -> 42.485), WAPE_28g 54.21 -> 49.77, Bias 0.469 -> 0.543. Yön val ile tutarlı, ama büyüklük test'te daha küçük (toptan beklentisinin zamanla oynaklığı).
- Bias hâlâ 0.54: toplam talebin ~%46'sı yine eksik tahmin ediliyor ve MA-28'in WAPE_28g'sini (val 39.30, test 43.17) yakalamıyor. Bunu yalnızca λ=1 ve uzun pencerelerle (W=365) yaklaşabildik, ama MAE sınırı aşılıyor. Stok kararı (28 günlük toplam) tek amaçsa MA-28 veya daha büyük λ hâlâ daha iyi; bu çalışma yalnızca "MAE en fazla %3 kötüleşsin" kısıtı altındaki en iyi noktayı verir.
- Seçim 5 tohumlu final ile aynı MAE kuralına göre yapıldı; keşifteki 1 tohumlu referans (36.311) ile 5 tohumlu referans (36.262) arası fark 0.05.

## Dosyalar
`build_lines.py`, `lines.parquet`, `model.py` (`predict`, `bulk_expectation`, `new_features`, `line_series`, `base_predict`, `lgbm_component`, `median_component`, `blend`, `combine`), `leak_test.py/.log`, `cache_comps.py` (bileşen önbelleği, `cache/`), `explore.py`, `explore_val.csv`, `final_eval.py`, `final_val.json`, `final_test.json`, `test_preds.parquet` (item_id, date, qty, pred, fold).
