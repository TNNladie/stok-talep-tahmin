# r2_a4 — Düşük tahmin yanlılığı ve 28 günlük toplam talep: Sonuçlar

Seçimler yalnızca `evaluate(..., "val")` (kesimler 2011-06-24, 07-22, 08-19) ile yapıldı; k ve katsayılar LOFO (2 katta seç, 3.de ölç).
`n_jobs=1`, keşifte tek tohum. Test yalnızca en sonda, seçilen 2 varyant için **bir kez** çalıştırıldı. Kodlar: `lib.py`, `totalmodel.py`, `model.py`,
`p1_daily.py` (günlük önbellek), `p2_total.py`, `p3_grid.py`, `p4_combo.py`, `p5_frontier.py`, `p6_test.py`; ham tablolar `grid_val.csv`, `combo_val.csv`, `frontier_val.csv`.

## Ana bulgu (dürüst özet)
- **WAPE_28g < 39.30 ile günlük MAE ≤ 38.0 birlikte sağlanamadı.** Val'de WAPE_28g'yi MA-28'in altına indiren her aday MAE'yi ~38.8–40'a çıkarıyor.
  Ortalama hedefli modeller büyük toptan siparişlerin ortalamasını hedefler, MAE ise medyanı ödüllendirir; seviyeyi yükseltince çoğu gün fazla tahmin edilir.
- Bu yüzden **iki ayrı çıktı** öneriyoruz: günlük MAE için mevcut final, stok toplamı için `predict_total`.
- Düzeltilen yanlılık: Bias 0.414 → 0.695 (val), WAPE_28g 59.02 → 38.01 (val); MAE 36.26 → 38.81 (+2.55).
- Dikkat: Poisson dahil hiçbir model Bias'ı 1'e çıkaramadı (en iyi ~0.9, yalnızca MA-28/büyük k ile). WAPE_28g'yi düşüren, aşırı küçük ürünlerde mutlak hatayı azaltmak; toplamı tam tutturmak değil.

## Deney 1 — Ortalama hedefli günlük model (val, tek tohum, yarı ömür 180)
`w` = açık gün medyanı ağırlığı. Referans: final MAE 36.262 / Bias 0.414 / WAPE_28g 59.02; MA-28 48.195 / 0.922 / 39.30.

| Model (kırpma) | w | MAE | WAPE | Bias | WAPE_28g |
|---|---|---|---|---|---|
| Tweedie 1.2 (0.99) | 0 / 0.2 / 0.4 | 37.561 / 37.160 / 36.876 | 87.00 / 86.03 / 85.33 | 0.571 / 0.543 / 0.515 | 46.93 / 48.60 / 50.53 |
| Tweedie 1.35 (0.99) | 0 / 0.2 / 0.4 | 37.316 / 36.976 / 36.761 | 86.36 / 85.55 / 85.02 | 0.534 / 0.513 / 0.493 | 50.02 / 51.15 / 52.43 |
| Tweedie 1.35 (yok) | 0 / 0.2 / 0.4 | 37.206 / 36.872 / 36.666 | 86.12 / 85.32 / 84.82 | 0.539 / 0.518 / 0.496 | 49.40 / 50.67 / 52.09 |
| Tweedie 1.35 (0.995) | 0 / 0.2 / 0.4 | 37.245 / 36.912 / 36.693 | 86.21 / 85.41 / 84.88 | 0.539 / 0.518 / 0.496 | 49.14 / 50.40 / 51.86 |
| Tweedie 1.5 (0.99) | 0 / 0.2 / 0.4 | 36.904 / 36.674 / 36.551 | 85.37 / 84.82 / 84.52 | 0.489 / 0.478 / 0.466 | 53.08 / 53.74 / 54.48 |
| Poisson (0.99) | 0 / 0.2 / 0.4 | 39.031 / 38.161 / 37.488 | 90.54 / 88.45 / 86.82 | 0.707 / 0.652 / 0.597 | 38.73 / 41.40 / 44.82 |
| **Poisson (yok)** | 0 / 0.2 / 0.4 | 39.166 / 38.245 / 37.535 | 90.88 / 88.67 / 86.95 | 0.721 / 0.664 / 0.606 | **38.75** / 41.08 / 44.35 |
| Poisson (0.995) | 0 / 0.2 / 0.4 | 39.073 / 38.213 / 37.537 | 90.62 / 88.56 / 86.93 | 0.710 / 0.654 / 0.599 | 38.95 / 41.42 / 44.74 |
| Final bag (5 tohum, T1.9, 0.99) | 0 / 0.2 / 0.4 | 36.503 / 36.316 / 36.262 | 84.33 / 83.90 / 83.78 | 0.402 / 0.408 / 0.414 | 60.46 / 59.74 / 59.02 |

Yorum: Tweedie gücü düştükçe (1.9 → 1.2) Bias ve WAPE_28g düzeliyor ama WAPE_28g ancak 47'ye iniyor; tek başına MA-28 altına yalnızca **Poisson** (w=0) iniyor. Kırpma kantili etkisiz (±0.1).
Medyan harmanı MAE'yi iyileştirir, WAPE_28g'yi bozar (w=0 → 0.4: Poisson 38.7 → 44.4).

## Deney 3 — Kalibrasyon final × k (LOFO)
k ∈ [0.6, 1.5], 0.05 adım.
| Ölçüt | k | MAE (LOFO) | WAPE_28g (LOFO) | Bias |
|---|---|---|---|---|
| MAE'ye göre | 1.00 | 36.321 | 58.93 | 0.416 |
| WAPE_28g'ye göre | 1.50 (sınırda) | 37.539 | 45.82 | 0.621 |
Salt çarpan, seviye hatasını düzeltemiyor (ürün bazında yanlılık farklı); WAPE_28g hâlâ MA-28'in çok üstünde.

## Deney 2 — İki çıktılı yaklaşım
(a) T̂ kaynakları: Poisson-günlük toplamı, MA-28×28, doğrudan toplam modeli (`totalmodel.py`), ve ortalamaları. (b) Şekil: final günlük profil.
Dağıtım: `gün = final × (T̂/Σfinal)^β` (β=1 tam dağıtım, β<1 kısmi). Doğrudan toplam modeli (LightGBM, ürün×haftalık kesim, hedef T/baz oranı):
tek başına WAPE_28g val: L2 39.79, Tweedie-1.3 **38.48**, MA-28 39.30 → MA-28'e göre anlamlı kazanç yok, tek başına zayıf; ortalamada işe yarıyor.

Seçilen seçim kuralı: `frontier_val.csv` — WAPE_28g ≤ 39 kısıtı altında (eğitim katlarında) MAE'yi en aza indiren (src, β, k); LOFO'da hem WAPE_28g<39.30 hem en düşük MAE olan aday. Özet (val, LOFO):

| Aday | k | MAE | WAPE_28g | Bias |
|---|---|---|---|---|
| final (referans) | 1.0 | 36.32 | 58.93 | 0.416 |
| A: T̂=Poisson, β=1 | 1.0 | 39.98 | 39.74 | 0.756 |
| A: T̂=MA-28, β=1 | 0.95 | 42.80 | 40.64 | 0.835 |
| A: T̂=(Poisson+MA28)/2, β=0.8 | 1.0 | 39.75 | 38.61 | 0.747 |
| **A: T̂=(Poisson+MA28+tot_tw)/3, β=0.8** | 0.95 | **39.40** | **38.47** | 0.723 |
| B: Poisson günlük doğrudan (k=1) | 1.0 | 39.85 | 39.74 | 0.756 |
| A: T̂=Poisson, β=0.6 (k LOFO) | – | 38.99 | 41.14 | 0.732 |

İki çıktılı dağıtım, doğrudan Poisson günlük tahmine göre belirgin üstünlük sağlamadı (fark ~0.4 MAE, gürültü düzeyi); ama tek bir modelle stok toplamını doğrudan kontrol etme ve final şeklini koruma avantajı var. Not: MAE ≤ 38 ancak β≈0.4'te (WAPE_28g ~41–43) görülüyor.

## Sızıntı notu
- Toplam modelin eğitim örnekleri: kesim c' yalnızca `c' = cut − 28 − 7j` (aynı haftanın günü); hedef penceresi (c', c'+28] → `c'+28 ≤ cut`; `fit_total` içinde `assert` var. Öznitelikler yalnızca ≤ c' verisini kullanır (geçen yıl penceresi dahil: c'−364 civarı); gelecek is_open takvimi dışında kesim sonrası bilgi yok. Hedef kırpma oranı 4 (eğitim hedefi ile sınırlı).
- Poisson/Tweedie modelleri harness'in `train_matrix` (≤ cut) kullanır; `mask_future` evaluate ile aynı tabloyu verir. Önbellek anahtarı (ad, cut) ile.
- k, β, kaynak seçimi yalnızca val; test'te değişiklik yapılmadı. Kural seçim kuralı için dosyada `p5_frontier.py`.

## Seçilenler: val + test (MAE katlar ortalaması)
Seçim: günlük MAE → mevcut final (`predict_daily`); toplam → `predict_total` = A:(Poisson+MA28+tot_tw)/3, K=0.95, β=0.8.

| Varyant | Split | MAE | WAPE | Bias | WAPE_28g | Kat MAE |
|---|---|---|---|---|---|---|
| predict_daily (final) | val | 36.262 | 83.78 | 0.414 | 59.02 | 30.733, 39.782, 38.272 |
| predict_daily (final) | **test** | 42.117 | 78.56 | 0.469 | 54.21 | 37.065, 46.196, 43.090 |
| predict_total | val | 38.809 | 89.91 | 0.695 | **38.01** | 34.172, 41.829, 40.425 |
| predict_total | **test** | 44.065 | 82.32 | 0.725 | **39.19** | 39.532, 48.547, 44.115 |
| MA-28 (referans) | val | 48.195 | – | 0.922 | 39.30 | – |
| MA-28 (referans) | test | 53.821 | 100.57 | 0.925 | 43.17 | 49.004, 56.764, 55.694 |

Test: toplam çıktının WAPE_28g'si final'den 15 puan, MA-28'den 4 puan iyi (39.19 vs 43.17); günlük MAE +1.95 kötü (42.12 → 44.07). Val'de MA-28 altına inme hedefi (38.01 < 39.30) sağlandı; test'te de MA-28'in altında. `test_preds_daily.parquet`, `test_preds_total.parquet` (item_id, date, qty, pred, fold).

## Hangi çıktı hangi metrikte en iyi?
| Metrik | En iyi | Değer (val) |
|---|---|---|
| Günlük MAE / WAPE | predict_daily (final) | 36.26 / 83.78 |
| WAPE_28g (toplam) | predict_total (iki çıktılı) | 38.01 |
| Bias (1'e yakınlık) | MA-28 (0.92) > predict_total (0.70) > final (0.41) | – |

## src/inventory/policy.py'ye bağlama önerisi
1. `recommend(forecast, ...)` içindeki `d_l` ve `d_lr` toplamlarını `predict_total` çıktısından hesapla (günlük `forecast` dizisi olarak ver, `forecast[:lead_time]` toplamı kullanılır; kod değişmez).
2. Günlük MAE raporlaması ve arayüzdeki günlük çizgi için `predict_daily` kalsın; iki çıktıyı aynı tahmin kesiminde birlikte üret (aynı final bag paylaşılır, ek maliyet: bir Poisson + bir toplam modeli).
3. Güvenlik stoku için `residual_std`, toplam çıktının kat hatalarından (28g toplam kalıntısı) hesaplanmalı; günlük kalıntı std'si MAE'ye göre şişkin değil ama yanlılığı (0.7) yansıtmaz.
4. Üretimde K=0.95 / β=0.8 sabitlerini dönem sonunda yeniden doğrula (3 kat, gürültülü).
