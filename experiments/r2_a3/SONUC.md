# r2_a3: Daha çok ürün üzerinde eğitim (global model), değerlendirme aynı 50 üründe

DURUM: Doğrulama (val) deneyleri tamamlandı. Test değerlendirmesi ÇALIŞTIRILAMADI: `run_test.py` çalıştırma isteği otomatik izin denetimi tarafından reddedildi. Bu yüzden aşağıdaki "Test" bölümü boştur ve `test_preds.parquet` henüz üretilmedi. Komut: `cd /home/claude/stok-talep-tahmin && python experiments/r2_a3/run_test.py` (yaklaşık 5 dk).

## Veri ve 50-ürün eşitlik kontrolü
`clean_online_retail(raw, "United Kingdom", top_n=N)` ile N=150/300/500 için `daily_topN.parquet` üretildi (110.850 / 221.700 / 369.500 satır). `daily_top50.parquet`, `data/processed/daily.parquet` kopyasıdır.
Kontrol (`build_data.py`): her N için ilk 50 ürünün satırları (item_id, date, qty, price, is_open) `data/processed/daily.parquet` ile birebir aynı (36.950 satır). `is_open` her günde tüm ürünler için aynı.
Sınırlama: top-N ürün seçimi tüm dönem satışına göre yapılıyor (doğrulama/test dönemi satışları dahil). Mevcut projeyle tutarlı, ama ürün kümesinde hafif ileriye bakma var; N büyüdükçe eklenen ürünlerin seçimi de bundan etkilenir.

## Yöntem
`model.py`: genişletilmiş tablo cut+28 gününe kırpılır, cut sonrası qty/price NaN yapılır, `make_feat` → `train_matrix(feat, cut)`, LightGBM (CFG parametreleri, Tweedie 1.9, 1000 ağaç), zaman ağırlığı 0.5^(yaş/180), ürün bazında 0.99 kantil kırpma. Harman: 0.6·LightGBM + 0.4·son 28 açık gün medyanı, kapalı gün 0. Tahmin yalnızca evaluate'in verdiği 50 ürün için. Keşif: n_jobs=1, tek tohum (42). Referans final (5 tohum) val MAE 36.262; aynı tarifin tek tohumlu N50 sonucu 36.311.

## Val sonuçları (3 kat ortalaması; süre = ilgili varyantın üç kesimlik eğitim + tahmin süresi, harman ve harmansız aynı fit'ten)
| Varyant | Harman MAE | WAPE | Bias | WAPE_28g | LGBM MAE | WAPE | Bias | WAPE_28g | Süre (sn) |
|---|---|---|---|---|---|---|---|---|---|
| N50 (ref, tek tohum) | 36.311 | 83.90 | 0.410 | 59.45 | 36.595 | 84.55 | 0.396 | 61.07 | 49 |
| N150 | 36.449 | 84.28 | 0.501 | 51.53 | 36.947 | 85.46 | 0.548 | 48.73 | 119 |
| N300 | 36.811 | 85.14 | 0.552 | 47.19 | 37.827 | 87.58 | 0.632 | 42.26 | 171 |
| N500 | 37.140 | 85.98 | 0.595 | 44.24 | 38.517 | 89.28 | 0.704 | 39.12 | 145 |
| N150 + hedef ölçekleme | 36.495 | 84.36 | 0.506 | 51.04 | 37.168 | 85.93 | 0.555 | 47.84 | 98 |
| N300 + hedef ölçekleme | 37.017 | 85.67 | 0.567 | 46.32 | 38.407 | 89.00 | 0.658 | 41.70 | 119 |
| N150 + item kategorik | 36.419 | 84.17 | 0.492 | 52.18 | 36.840 | 85.12 | 0.532 | 49.48 | 105 |
| N300 + item kategorik | 36.622 | 84.67 | 0.543 | 47.81 | 37.398 | 86.52 | 0.617 | 42.93 | 154 |
| N150 + 50 ürün ×2 | 36.310 | 83.94 | 0.467 | 54.15 | 36.673 | 84.80 | 0.491 | 52.55 | 89 |
| N150 + 50 ürün ×5 | **36.257** | 83.81 | 0.448 | 55.85 | 36.502 | 84.37 | 0.459 | 55.34 | 80 |
| N300 + 50 ürün ×2 | 36.512 | 84.44 | 0.505 | 50.96 | 37.154 | 85.99 | 0.555 | 47.61 | 160 |
| N300 + 50 ürün ×5 | 36.294 | 83.86 | 0.455 | 55.31 | 36.649 | 84.69 | 0.470 | 54.41 | 132 |

Süreler 3 ajanın paralel çalıştığı makinede ölçüldü, karşılaştırmada gürültülüdür.
Referans (verilen): final MAE 36.262 / WAPE 83.78 / Bias 0.414 / WAPE_28g 59.02; MA-28 MAE 48.195 / Bias 0.922 / WAPE_28g 39.30.

## Bulgular
- Daha çok ürün günlük MAE'yi iyileştirmedi: N büyüdükçe MAE kötüleşti (N500 en kötü). Eklenen ürünler daha düşük hacimli ve farklı dağılımlı; 50 ürünün sinyalini sulandırıyor.
- Buna karşılık Bias (1'e yaklaşır) ve özellikle WAPE_28g belirgin iyileşti (59.45 → 44.24 N500'de). Model toplam seviyeyi daha az düşük tahmin ediyor. Stok kararı açısından N150/N300 ilginç; MAE'den ödün veriyor.
- Hedef ölçekleme ve item kategorik yardımcı olmadı (MAE aynı N'den kötü ya da eşit).
- 50 ürüne yüksek örnek ağırlığı (×5) MAE kaybını kapatıyor: N150_w5 hem MAE'de en iyi hem Bias ve WAPE_28g'de N50'den iyi.
- MAE farkları (36.257 vs 36.311) tek tohum ve 3 kat için gürültü düzeyinde; kazanç MAE'de değil Bias/WAPE_28g'de.

## Seçim
Seçilen: N=150, 50 ürün örnek ağırlığı ×5 (`model.py` DEFAULT). Gerekçe: val MAE'de en düşük (36.257), Bias 0.410→0.448 ve WAPE_28g 59.45→55.85 ile N50'ye göre kötüleşme yok, iki ölçüt de iyileşti; maliyet N300'den düşük. N300_w5 (36.294, WAPE_28g 55.31) ikinci. Dürüst not: yalnızca MAE hedefi için kazanç marjinal; WAPE_28g'yi N150/N300 yalın halleri daha çok iyileştirir (51.5 / 47.2) ama MAE'yi 0.14 / 0.50 artırır.

## Test (tek seferlik, seçilen varyant)
ÇALIŞTIRILAMADI (yukarıya bakın). `run_test.py` seçilen N150_w5'i harman ve harmansız, ayrıca referans olarak aynı tarifle N50'yi test katlarında değerlendirir ve `test_preds.parquet` ile `test_results.json` yazar.

## Dosyalar
`model.py` (predict, predict_lgbm_only, fit_predict), `build_data.py`, `run_val.py`, `run_test.py`, `daily_top{50,150,300,500}.parquet`, `val_results.jsonl`, `val.log`.
