# Haftalık talep tahmini: yeniden kurulum raporu

Dal: `yeniden-kurulum` · Veri: UCI Online Retail II · Hedef kitle: ekip ve danışman.
Tüm sayılar `results/` altındaki CSV dosyalarından alınmıştır. Bağımsız denetim: [denetim_raporu.md](denetim_raporu.md).

## 1. Özet

- Önceki çalışma sıfırdan yeniden kuruldu: veri temizliği etiketli ve raporlu, hedef günlük yerine **haftalık**, 4 hafta ufuklu, **9 temel yöntem**, **rolling-origin** doğrulama (29 doğrulama + 17 test origin'i).
- Nihai model: ürün bazında **doğrudan çok ufuklu global LightGBM** (ölçekli L1 hedef, 5 tohum) ve `mmed_8` ile `seasonal_ma_8` ile **0.6 / 0.2 / 0.2 topluluk** (`lgbm_ens`). Seçimin tamamı doğrulama döneminde yapıldı, test bir kez çalıştırıldı.
- Test (17 origin, 100 ürün): `lgbm_ens` haftalık WAPE **52.86**, WAPE_4w **37.74**, Bias 0.86. En iyi temel yöntem `mmed_8`: 53.38 / 41.83 / 0.73.
- Haftalık WAPE'deki fark yalnızca **−0.52 puan (−%1.0)** ve istatistiksel olarak **anlamlı değil** (DM p = 0.65). Proje ölçütü (en iyi temel yönteme göre haftalık WAPE'de en az %10 iyileşme) **sağlanmadı**.
- 4 haftalık toplam hatada (WAPE_4w) `mmed_8`'e göre −4.10 puan (−%9.8), anlamlı (p = 0.0003, 16/17 origin'de kazanç). Testteki en iyi WAPE_4w temel yöntemi `croston_sba`'ya karşı fark (−1.68) anlamlı değil (p = 0.35).
- Stok simülasyonunda `lgbm_ens`, `ma_8` ile yaklaşık aynı dolum oranına yaklaşık %8-10 daha az ortalama stokla ulaşıyor. Kazanç mütevazı.
- Haftalık hatanın büyük kısmı (yaklaşık %50 düzeyinde bir gürültü tabanı) toptan siparişlerden geliyor; bu yöntemle aşılamıyor.
- Dürüst sonuç: yeni kurulum doğru ve yeniden üretilebilir bir değerlendirme çerçevesi sağlıyor; model çok güçlü temel yöntemlere karşı küçük, çoğunlukla 4 haftalık toplamda anlamlı bir üstünlük sunuyor.

## 2. Neden yeniden kuruldu

| Eski çalışmadaki eksik | Yeni kurulumda ne değişti |
|---|---|
| Ürün olmayan kodlar (POST, DOT, M, BANK CHARGES, AMAZONFEE, hediye çekleri) temizlenmemişti | Kural tabanlı `non_product` etiketi: 5,869 satır, 29 farklı kod |
| İptal eşleştirme yalnızca aynı gün ve aynı miktarla, müşteri bilgisi olmadan yapılıyordu | Aynı müşteri + ürün, miktar tam tutuyor, iptal zamanı ≥ satış zamanı, bire bir eşleşme |
| Satır etiketi ve kalite raporu yoktu | Her satıra `line_type`, `cancelled`, `is_valid_sale`, `is_bulk` etiketi; otomatik `reports/veri_kalitesi.md` |
| Ürün seçimi toplam adede göre yapılıyordu, toptan sipariş ürünlerini öne çıkarıyordu | Sipariş sıklığına göre seçim, aktif hafta payı ≥ 0.8 koşulu |
| Günlük hedef; kapalı günler için Noel'e özel ayarlamalar gerekiyordu | Haftalık hedef (pazartesi-pazar), kapalı gün sorunu ortadan kalktı; açık gün sayısı öznitelik |
| Yalnızca 4 zayıf temel yöntem vardı; iddia edilen %21.9 kazanç MA-28'e göreydi, medyan temelli bir yöntem LightGBM'e neredeyse yetişiyordu | 9 temel yöntem (medyan, Croston-SBA, mevsimsel dahil); kazanç en iyi temel yönteme göre raporlanıyor |
| Yalnızca 3 değerlendirme kesim noktası vardı | Rolling-origin: 29 doğrulama + 17 test origin'i |
| Ayar yalnızca yaz katlarında yapılmıştı, test birden çok kez incelenmişti | Doğrulama hem 2010 hem 2011 dönemlerini kapsıyor, test bir kez çalıştırıldı |
| MAPE kararsızdı, Bias yoktu | WAPE, MASE, Bias, WAPE_4w; MAPE kullanılmıyor |

## 3. Veri

**Kaynak.** UCI Online Retail II, 1,067,371 ham satır, 2009-12-01 ile 2011-12-09 arası, iki sayfa. Üretim: `python -m src.data.clean`.

**Temizleme adımları** (`reports/veri_kalitesi.md`, etiketler birbirini dışlar):

| Adım | Satır | Birim |
|---|---:|---:|
| Ham satırlar | 1,067,371 | 10,608,492 |
| `duplicate` | 34,335 | 198,713 |
| `non_product` | 5,869 | 15,342 |
| `cancel` | 17,914 | -467,739 |
| `adjustment` | 5,957 | -325,699 |
| `sale` | 1,003,296 | 11,187,875 |
| Satış, iptal ile eşleşen (`cancelled`) | 6,227 | 405,016 |
| Geçerli satış (`is_valid_sale`) | 997,069 | 10,782,859 |
| Geçerli satış, United Kingdom | 918,338 | 8,885,459 |
| Seçili ürünler (tüm dönem) | 155,960 | 1,896,262 |

**Etiketler.** `duplicate`, `non_product`, `cancel`, `adjustment`, `sale`; `sale` alt kümesi için `cancelled` ve `is_valid_sale`. `is_bulk`: ürün bazlı 0.99 yüzdeliğini ve 50 adedi aşan kalemler; yalnızca analiz içindir, model hedefinde kullanılmaz. Toptan birim payı seçili ürünlerde %15.51.

**Ürün seçimi.** United Kingdom; aktif hafta payı ≥ 0.8; ilk satış verinin ilk 8 haftasında; sipariş sayısına göre ilk 100 ürün.

**Haftalık tablo.** Ürün × hafta (Pzt-Paz), eksik hafta 0 ile doldurulur; 2009-12-07 ile 2011-11-28 arası 104 tam hafta, 10,400 satır. Sütunlar: `qty` (hedef), `n_orders`, `n_customers`, `price`, `store_qty` (mağaza toplamı), `store_open_days`. Hücrelerin %4.1'i sıfır talep.

**Talep sınıfları** (Syntetos-Boylan): erratic 70, smooth 30 ürün.

## 4. Doğrulama yöntemi

Rolling-origin, haftalık adım, ufuk 4 hafta. Origin, eğitimde görülen son haftadır; tahmin origin+1 ... origin+4 içindir.

| Küme | Dönem (origin) | Origin sayısı | Satır/model |
|---|---|---:|---:|
| Doğrulama 2010 | 2010-08-30 ... 2010-11-08 | 11 | |
| Doğrulama 2011 | 2011-03-07 ... 2011-07-04 | 18 | |
| Doğrulama toplam | | 29 | 11,600 |
| Test | 2011-07-11 ... 2011-10-31 | 17 | 6,800 |

**Ölçütler.**
- WAPE = 100 · Σ|e| / Σy (düşük iyi).
- Bias = Σtahmin / Σgerçek (1 yansız, <1 eksik tahmin).
- MASE = satır bazlı |e| / ölçek, ölçek origin'e kadarki geçmişten hesaplanır.
- WAPE_4w: her (origin, ürün) için 4 haftalık tahmin toplamı ile gerçek toplam üzerinden WAPE. Stok kararı açısından haftalık hatadan daha ilgili.
- MAE ve RMSE de CSV'lerde mevcut.

**Seçim kuralı.** Tüm model ve topluluk seçimleri yalnızca doğrulama origin'lerinde yapıldı. Test bir kez, `FINAL_CONFIG` yazıldıktan sonra çalıştırıldı.

## 5. Temel yöntemler

| Yöntem | Açıklama |
|---|---|
| `naive` | Son gözlenen hafta değeri |
| `seasonal_naive_52` | Hedef haftadan 52 hafta önceki değer |
| `ma_4`, `ma_8`, `ma_13` | Son 4, 8, 13 haftanın ortalaması |
| `mmed_8` | Son 8 haftanın medyanı |
| `ses` | Ürün başına basit üssel düzeltme |
| `croston_sba` | Kesikli talep için Croston, Syntetos-Boylan düzeltmeli |
| `seasonal_ma_8` | MA(8) × mağaza düzeyinde bir yıl önceden hesaplanan mevsim oranı (0.5-2.5 aralığında) |

**Doğrulama (29 origin)**

| Model | WAPE | WAPE_4w | Bias | MASE |
|---|---:|---:|---:|---:|
| mmed_8 | 51.10 | 38.60 | 0.778 | 0.884 |
| seasonal_ma_8 | 52.08 | 36.90 | 0.900 | 0.891 |
| ma_8 | 52.69 | 37.50 | 0.908 | 0.897 |
| ses | 52.78 | 37.31 | 0.918 | 0.889 |
| ma_13 | 52.97 | 38.58 | 0.868 | 0.920 |
| croston_sba | 53.02 | 38.02 | 0.855 | 0.929 |
| ma_4 | 54.69 | 39.64 | 0.932 | 0.909 |
| naive | 65.91 | 53.97 | 0.969 | 1.081 |
| seasonal_naive_52 | 71.14 | 51.30 | 1.042 | 1.186 |

**Test (17 origin)**

| Model | WAPE | WAPE_4w | Bias | MASE |
|---|---:|---:|---:|---:|
| mmed_8 | 53.38 | 41.83 | 0.730 | 0.910 |
| croston_sba | 54.03 | 39.42 | 0.833 | 0.928 |
| ma_13 | 55.09 | 40.41 | 0.879 | 0.947 |
| ses | 55.80 | 40.49 | 0.912 | 0.957 |
| ma_8 | 55.83 | 40.43 | 0.899 | 0.938 |
| ma_4 | 58.92 | 44.87 | 0.921 | 0.987 |
| naive | 69.12 | 58.53 | 0.927 | 1.147 |
| seasonal_ma_8 | 69.31 | 53.66 | 1.172 | 1.120 |
| seasonal_naive_52 | 79.31 | 53.77 | 1.237 | 1.319 |

## 6. Model

**Yapı.** Tek global LightGBM, doğrudan çok ufuklu (ufuk `h` ∈ {1..4} bir öznitelik; her çapa-ufuk çifti bir eğitim satırı). Hedef `y / s`, `s` = çapa haftasındaki 26 haftalık ortalama + 1; tahmin `× s`. Her origin'de eğitim yalnızca `hedef hafta ≤ origin` satırlarıyla yapılır (kodda assert).

**Öznitelik grupları** (hepsi çapa haftasında bilinen bilgi): `lags`, `roll` (ortalama/medyan), `ewm`, `zero` (sıfır payı), `trend`, `orders` (sipariş ve müşteri sayıları), `store` (mağaza düzeyi), `price`, `calendar` (hafta numarası, Noel'e uzaklık, açık gün), `yearago` (bir yıl önceki değerler). Ek olarak `item_id` kategorik.

**Parametreler.** `objective=l1`, `num_leaves=7`, `min_child_samples=100`, `n_estimators=250`, `learning_rate=0.04`, `feature_fraction=0.8`, `bagging_fraction=0.8`, `reg_lambda=5`. 5 tohum ortalaması. Topluluk: `lgbm` 0.6, `mmed_8` 0.2, `seasonal_ma_8` 0.2 (doğrulamada iki aday arasından seçildi).

**Deney özeti** (doğrulama WAPE, 29 origin; `results/model_experiments.csv`):

| Deney | val WAPE | val WAPE_4w |
|---|---:|---:|
| Ölçekli hedef + L1 (g00) | 51.63 | 38.09 |
| Ölçekli hedef + L2 (g01) | 56.96 | 41.59 |
| Ham qty + Tweedie (g04) | 55.39 | 40.33 |
| Ham qty + Poisson (g05) | 55.43 | 40.18 |
| log1p + L2 (g06) | 52.36 | 39.60 |
| + winsor %99 (g07) | 51.74 | 38.14 |
| + `item_id` kategorik (g08) | 50.86 | 37.11 |
| Küçük model (leaves 7, mcs 100, 300 ağaç) (h1) | 50.45 | 36.83 |
| Ölçek `mean_26` (s_scale_mean_26) | 50.72 | 36.78 |
| Seçilen: küçük + `mean_26` + item_cat, 5 tohum (d_all_5seeds) | 50.34 | 36.59 |
| Topluluk 0.6/0.2/0.2 | **49.83** | **35.82** |

Çıkarımlar:
- L1 hedefi ve ölçekleme en önemli kararlar: L2 hedefi yaklaşık 5 puan kötü, ham qty ile Tweedie/Poisson yaklaşık 4 puan kötü. Bu veri toptan siparişlerle sivri olduğundan medyana yakın tahmin yapan L1 uygun.
- `item_id` kategorik yaklaşık **0.8 puan** kazandırdı; `item_id` kaldırıldığında WAPE 50.36 → 50.96.
- Öznitelik grubu çıkarma deneylerinin her biri en fazla yaklaşık 0.2 puan etki etti (g08 50.86'ya karşı 50.83-51.15); gruplar tek tek belirleyici değil, fark gürültü düzeyinde.
- Winsorization fayda sağlamadı (50.34 → 50.29, gürültü düzeyi).
- Küçük model ve daha güçlü düzenleme biraz yardım etti; büyük model (leaves 31) kötüleşti (51.77).

**En önemli öznitelikler** (son test origin'inde eğitilen tek model, gain payı): `item_id` %35.2, `ya_mean3` %11.2, `woy` %10.8, `ewm_03` %7.8, `median_4` %7.5, `lag_1` %4.3, `weeks_to_xmas` %2.9, `ya_qty` %2.4, `orders_mean_4` %2.4, `median_8` %2.0.

![Özellik önemi](figures/ozellik_onemi.png)

## 7. Sonuçlar

**Test dönemi (17 origin)**

| Model | WAPE | WAPE_4w | Bias | MASE | RMSE |
|---|---:|---:|---:|---:|---:|
| **lgbm_ens** | **52.86** | **37.74** | 0.862 | 0.883 | 215.1 |
| mmed_8 | 53.38 | 41.83 | 0.730 | 0.910 | 226.9 |
| croston_sba | 54.03 | 39.42 | 0.833 | 0.928 | 217.8 |
| ma_13 | 55.09 | 40.41 | 0.879 | 0.947 | 215.5 |
| ses | 55.80 | 40.49 | 0.912 | 0.957 | 221.1 |
| ma_8 | 55.83 | 40.43 | 0.899 | 0.938 | 219.1 |
| ma_4 | 58.92 | 44.87 | 0.921 | 0.987 | 227.1 |
| naive | 69.12 | 58.53 | 0.927 | 1.147 | 271.1 |
| seasonal_ma_8 | 69.31 | 53.66 | 1.172 | 1.120 | 245.0 |
| seasonal_naive_52 | 79.31 | 53.77 | 1.237 | 1.319 | 284.0 |

![Model karşılaştırması](figures/model_karsilastirma.png)

**Ufka göre WAPE (test)**

| Model | h=1 | h=2 | h=3 | h=4 |
|---|---:|---:|---:|---:|
| lgbm_ens | 51.05 | 52.32 | 53.71 | 54.29 |
| mmed_8 | 51.66 | 53.12 | 54.06 | 54.61 |
| croston_sba | 52.56 | 54.11 | 54.69 | 54.70 |
| ma_8 | 54.29 | 56.03 | 56.58 | 56.36 |

![Ufka göre hata](figures/ufka_gore_hata.png)

Not: grafiğin y ekseni 51'den başlar; farklar görsel olarak büyük görünür, gerçekte 0.3-0.8 puandır.

**Anlamlılık** (denetim raporu, origin bazında Diebold-Mariano HLN ve blok bootstrap; fark = WAPE_model − WAPE_temel, negatif model lehine):

| Karşılaştırma (test) | Ölçüt | Fark | %95 GA (blok bootstrap) | p (DM-HLN) | Origin kazanımı |
|---|---|---:|---|---:|---|
| lgbm_ens − mmed_8 | WAPE | −0.52 | [−1.63, +1.78] | 0.65 | 12/17 |
| lgbm_ens − mmed_8 | WAPE_4w | −4.10 | [−5.14, −2.82] | 0.0003 | 16/17 |
| lgbm_ens − croston_sba | WAPE | −1.17 | [−3.66, +2.58] | 0.56 | 12/17 |
| lgbm_ens − croston_sba | WAPE_4w | −1.68 | [−4.30, +0.92] | 0.35 | 11/17 |

Doğrulamada (29 origin) `mmed_8`'e karşı fark WAPE'de −1.28 (p = 0.013), WAPE_4w'de −2.78 (p = 0.0003).

**Proje ölçütü değerlendirmesi.**
- Ölçüt: en iyi temel yönteme göre haftalık WAPE'de en az %10 iyileşme. Gerçekleşen: 52.86 / 53.38 − 1 = **−%1.0**. **Ölçüt sağlanmadı.**
- Haftalık WAPE'deki fark istatistiksel olarak anlamlı değil.
- WAPE_4w'de `mmed_8`'e göre −%9.8 (41.83 → 37.74), anlamlı. Bu kazancın önemli bir kısmı `mmed_8`'in sistematik eksik tahmininden gelir (Bias 0.73; modelde 0.86). `croston_sba`'ya (WAPE_4w 39.42) karşı fark anlamlı değil.
- Eski çalışmadaki %21.9'luk iddia zayıf bir temel yönteme göreydi; güçlü temel yöntemlerle bu düzey tekrarlanmadı.

## 8. Stok simülasyonu

Haftalık gözden geçirmeli, tedarik süresi 1 hafta, karşılanamayan talep kaybolur; kalıntı standart sapması doğrulama tahminlerinden alınır. Test dönemi, 100 ürün, toplam talep 311,833 adet (`results/stok_simulasyonu.csv`).

| Model | Hedef servis | Dolum oranı (toplam) | Ort. eldeki stok | Stoksuz ürün-hafta | Stok / karşılanan birim |
|---|---:|---:|---:|---:|---:|
| lgbm_ens | 0.90 | 0.902 | 260.0 | 176 | 1.57 |
| lgbm_ens | 0.95 | 0.928 | 324.7 | 130 | 1.91 |
| lgbm_ens | 0.98 | 0.950 | 400.4 | 97 | 2.30 |
| mmed_8 | 0.90 | 0.879 | 231.2 | 224 | 1.43 |
| mmed_8 | 0.95 | 0.910 | 295.9 | 163 | 1.77 |
| mmed_8 | 0.98 | 0.938 | 371.8 | 120 | 2.16 |
| ma_8 | 0.90 | 0.906 | 287.5 | 167 | 1.73 |
| ma_8 | 0.95 | 0.931 | 355.1 | 128 | 2.08 |
| ma_8 | 0.98 | 0.950 | 433.9 | 91 | 2.49 |
| croston_sba | 0.90 | 0.897 | 266.5 | 204 | 1.62 |
| croston_sba | 0.95 | 0.925 | 333.5 | 150 | 1.97 |
| croston_sba | 0.98 | 0.947 | 412.0 | 106 | 2.37 |

![Stok dengesi](figures/stok_dengesi.png)

Yorum:
- `lgbm_ens`, `ma_8` ile neredeyse aynı dolum oranına (0.95 hedefinde 0.928 ve 0.931) yaklaşık %8.6 daha az ortalama stokla ulaşıyor (324.7 ve 355.1); 0.90 ve 0.98 hedeflerinde de %9.6 ve %7.7 daha az.
- `mmed_8` daha az stok tutuyor ama daha düşük dolum oranı veriyor; sistematik eksik tahminin bedeli.
- Gerçekleşen dolum oranları tüm yöntemlerde hedef servis düzeyinin altında kaldı (ör. 0.95 hedefinde ~0.93). Normal hata varsayımı toptan siparişli sivri taleple tam uyuşmuyor.
- Üstünlük mütevazı; tek test dönemi ve tek simülasyon yolu.

## 9. Gelecek 4 hafta tahmini

`make forecast` tüm 104 haftayla eğitilmiş modelle 2011-11-28 sonrasındaki 4 haftayı (2011-12-05 ... 12-26) tahmin eder (`results/forecast_next_4w.csv`, 100 ürün; kalıntı std., güvenlik stoku, yeniden sipariş noktası, sipariş miktarı dahil).

| Hafta | Toplam tahmin (adet) |
|---|---:|
| w1 | 16,153 |
| w2 | 13,589 |
| w3 | 8,306 |
| w4 | 6,249 |
| **4 hafta toplam** | **44,297** |

Geçen yılın aynı haftalarında (2010-12-06 ... 12-27) bu 100 ürün 50,770 adet satmıştı; tahmin **%12.7 daha düşük**. Verinin son 4 haftası 97,461 adetti; düşüş Noel öncesi azalan toptan ve mağaza talebi ile yılbaşı kapanışını yansıtıyor (veride 2010-12-27 haftasında açık gün 0). Modelin genel eksik tahmin eğilimi (Bias 0.86) de bu farkın bir kısmını açıklayabilir.

## 10. Sınırlamalar ve dürüst notlar

- **Gürültü tabanı.** Toptan siparişler yüzünden haftalık WAPE'nin yaklaşık %50 düzeyinde bir tabanı var. Güçlü yöntemler bile bu tabanı pek aşamaz; ölçüt kazanımı bu yüzden küçük.
- **O1.** Haftalık WAPE kazancı testte anlamlı değil; yalnızca `mmed_8`'e karşı WAPE_4w anlamlı. Test yalnızca 17 origin.
- **O2.** `store_qty` tek seferlik toptan tasfiyelere duyarlı: 2010-09-27 haftasının 210,229 birimlik "zirvesi" büyük ölçüde tek bir faturadan (524174) ve toptan kalemlerden geliyor, mevsimsel değil. Bu yüzden `seasonal_ma_8` Eylül 2011 origin'lerinde mevsim oranını 2.1'e çıkarıyor ve testte WAPE 69.3'e düşüyor. Topluluğun %20'si bu bileşen.
- **O3.** `seasonal_ma_8`, 2010 doğrulama döneminde bir yıl öncesi olmadığı için `ma_8` ile aynı çalıştı (val_WAPE_2010 = 47.647 her ikisinde); mevsim bileşeni Eylül zirvesinde hiç sınanmadı. Test sonrası gözlem: tek başına LGBM testte 51.19 / 36.58 (Bias 0.80), topluluktan (52.86 / 37.74) iyi. Bilgi testten geldiği için yapılandırma değiştirilmedi, yalnızca raporlanıyor.
- **K1.** Doğrulama ve test hedef haftaları 2011-07-18, 07-25 ve 08-01'de çakışıyor (test satırlarının %8.8'i). Test sonrası yeniden seçime yol açmamak için değiştirilmedi, belgelendi.
- **K2.** Ürün seçimi tüm dönemi kullanıyor (hayatta kalma yanlılığı). Ölçülen etki: yalnızca 2011-07-18 öncesi veriyle seçimde örtüşme 95/100, sıralama değişmiyor, mutlak WAPE yaklaşık 0.2-0.5 puan iyimser.
- **K5.** `price` sütunu baştaki satışsız haftalarda `bfill` ile geleceğe bakıyor; test çapalarında etkisi sıfır.
- **Kısmi iptaller.** Miktarı tutmayan iptaller satıştan düşülmüyor (yaklaşık 46 bin birim, geçerli satışların %0.4'ü). Eşleşen iptal yalnızca %34.8.
- **Temel yöntem test sırası (K6).** `baselines_test.csv` model seçiminden önce üretildi; seçim kodu bunu kullanmıyor.
- **Müşteri bilgisi.** Geçerli satırların %22.7'sinde müşteri numarası yok.
- Tek veri seti, tek ülke (UK), 100 ürün, tek test penceresi. Genelleme iddiası yok.

## 11. Sonraki adımlar

1. **Dayanıklı `store_qty`:** toptan kalemleri dışlayan seri (ya da sipariş sayısı) ile mevsim oranını ve `ya_store_idx` özniteliklerini yeniden hesapla; yalnızca doğrulamada değerlendir.
2. **Kantil tahminleri:** L1 yerine kantil modeller ile güvenlik stokunu normal varsayımı olmadan hesapla.
3. **Ayrı toptan sipariş modeli:** normal talep ile toptan siparişi ayrı modelle; toptan kısım için sipariş olasılığı.
4. **Daha fazla ürün:** 100'ün ötesine, farklı talep sınıflarını da kapsayacak şekilde genişlet.
5. **Dış veri kontrolü:** M5 ya da Store Item Demand ile yöntemin genelleme testi.
6. Doğrulama dönemini 2011-06-13'te bitirerek (embargo) K1'i gidermek, bir sonraki turda seçim yeniden başlayacağı için.

## 12. Yeniden üretim

```bash
make install       # bağımlılıklar
make data          # indir + temizle (data/processed/weekly.parquet, reports/veri_kalitesi.md)
make baselines     # temel yöntemler, doğrulama ve test
make validate      # model deneyleri ve topluluk seçimi (yalnızca doğrulama)
make test-stage    # test bir kez + şekiller
make run           # uçtan uca akış (src.pipeline)
make forecast      # sonraki 4 hafta tahmini ve sipariş önerisi
make test          # pytest
make lint          # ruff
make demo          # internetsiz sentetik veriyle hızlı akış
```

Stok simülasyonu: `python -m src.inventory.simulate`. Şekilleri eğitim yapmadan kayıtlı tahminlerden yeniden çizmek için `make_from_predictions` (`src/make_figures.py`).
