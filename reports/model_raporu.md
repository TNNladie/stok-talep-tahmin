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
- Kantil politika (test): aynı nominal %95 hedefte kantil politikası toplam maliyeti yaklaşık %20 düşürüyor (23,452; `lgbm_ens` nokta+normal 29,466), ancak bu **ücretsiz bir kazanç değil**: esas olarak daha çok stok tutuyor (ortalama 479 ve 325 adet) ve hedefine gerçekten ulaşıyor (dolum oranı 0.945 ve 0.891; nokta+normal, modelin eksik tahmin yanlılığı yüzünden hedefin altında kalıyor). Aynı ortalama stokta iki politika eşit ya da nokta+normal biraz daha iyi; her politika kendi maliyet-optimal hizmet düzeyinde sabit tedarik süresinde fark ±%6 içinde, rastgele 1-2 hafta tedarikte kantil politikası yaklaşık %12 daha ucuz. Kantil politikasının değeri kalibrasyonda (söz verilen hizmet düzeyi gerçekten sağlanıyor) ve tedarik süresi belirsizliğine dayanıklılıkta; ayrıntı ve duyarlılık özeti için bkz. 11 ve [denetim_raporu_2.md](denetim_raporu_2.md).
- Arayüz: "Depo Etiketi" Streamlit ekranı sipariş fişi, %80 ve %90 aralık bandı, Monte Carlo stok yelpazesi, sipariş listesi indirme ve CSV stok yükleme sunar (`make app`; bkz. 13).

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

## 10. Aralık tahmini (kantil)

Güvenlik stoku (z · σ) artıkların normal olduğunu varsayar; analiz raporu bu varsayımın tutmadığını gösterir ([12. Analizler](#12-analizler)). Bu nedenle haftalık talep ve 2/4 haftalık toplam talep için q05 ... q95 kantilleri üretildi. İki yöntem doğrulama döneminde (29 origin) karşılaştırıldı; seçim yalnızca doğrulama pinball kaybı ve kapsama oranlarına göre yapıldı, test bir kez çalıştırıldı.

- **`lgbm`**: her kantil için ayrı LightGBM kantil regresyonu (nokta modelle aynı öznitelik ve eğitim çerçevesi, hedef `y / s`).
- **`residual`**: nokta tahmin (`lgbm_ens`) + kalibrasyon origin'lerindeki (2010-05-03 ... 2010-08-23) ölçekli hataların (`(y − tahmin) / ölçek`) ufuk bazlı kantilleri.

**Doğrulama (29 origin; %80 ve %90 nominal kapsama)**

| Yöntem | Düzey | Pinball | Kapsama %80 | Genişlik %80 (ort. / göreli) | Kapsama %90 | Genişlik %90 (ort. / göreli) | Seçildi |
|---|---|---:|---:|---:|---:|---:|:---:|
| LightGBM kantil regresyonu | Haftalık | 0.1641 | 73.0 | 257.7 / 1.32 | 84.4 | 360.0 / 1.85   |
| LightGBM kantil regresyonu | 2 haftalık toplam | 0.1337 | 70.8 | 412.6 / 1.07 | 82.3 | 550.5 / 1.43   |
| LightGBM kantil regresyonu | 4 haftalık toplam | 0.1201 | 65.1 | 643.7 / 0.83 | 77.4 | 915.6 / 1.17   |
| Artık yöntemi (lgbm_ens + kalibrasyon) | Haftalık | 0.1640 | 83.5 | 315.0 / 1.62 | 91.8 | 454.0 / 2.33  Evet |
| Artık yöntemi (lgbm_ens + kalibrasyon) | 2 haftalık toplam | 0.1303 | 82.8 | 509.8 / 1.33 | 91.3 | 728.7 / 1.90  Evet |
| Artık yöntemi (lgbm_ens + kalibrasyon) | 4 haftalık toplam | 0.1123 | 82.4 | 921.9 / 1.18 | 90.4 | 1315.9 / 1.69  Evet |

Çıkarımlar:
- LightGBM kantil regresyonu **alt kapsıyor**: %80 aralık gerçeğin yalnızca %73'ünü (haftalık), %71'ini (2 haftalık toplam) ve %65'ini (4 haftalık toplam) içeriyor. Bu yöntem seçilmedi.
- Artık yöntemi kapsamayı nominal değerlere yakın tutuyor (%80 aralık: %83.5 / %82.8 / %82.4; %90 aralık: %91.8 / %91.3 / %90.4).
- Haftalık pinball iki yöntemde eşit (0.1640 ve 0.1641); 4 haftalık toplamda artık yöntemi daha düşük pinball veriyor (0.1123 ve 0.1201). Seçim bu nedenle artık yönteminden yana yapıldı.
- Artık yönteminin aralıkları, LightGBM'e göre daha geniş; kapsama iyileşmesinin bedeli budur.

**Test (17 origin; bir kez çalıştırıldı; yalnızca seçilen yöntem)**

| Yöntem | Düzey | Pinball | Kapsama %80 | Genişlik %80 (ort. / göreli) | Kapsama %90 | Genişlik %90 (ort. / göreli) |
|---|---|---:|---:|---:|---:|---:|
| Artık yöntemi (lgbm_ens + kalibrasyon) | Haftalık | 0.1706 | 78.8 | 292.1 / 1.55 | 89.0 | 425.3 / 2.25 |
| Artık yöntemi (lgbm_ens + kalibrasyon) | 2 haftalık toplam | 0.1365 | 79.0 | 474.1 / 1.28 | 88.6 | 701.5 / 1.89 |
| Artık yöntemi (lgbm_ens + kalibrasyon) | 4 haftalık toplam | 0.1184 | 77.2 | 865.5 / 1.15 | 88.2 | 1240.4 / 1.64 |

Test döneminde artık yönteminin kapsaması hafif biçimde düşük kaldı: %80 aralık haftalık düzeyde %78.8, 4 haftalık toplamda %77.2 kapsadı; %90 aralık ise %89.0 ve %88.2 oldu. Yani aralıklar nominal hedefin biraz altında kalıyor; 17 origin'lik test bu farkı kesin olarak ölçmek için küçük. Bu bilgi stok politikası değerlendirmesinde (bkz. 11) dikkate alınmalıdır.

![Tahmin aralığı](figures/tahmin_araligi.png)

## 11. Maliyet ve stok politikası

**Maliyet parametreleri** (`configs/config.yaml`, `inventory` bölümü; fiyat = haftalık tablodaki birim fiyat):

| Parametre | Değer | Anlamı |
|---|---:|---|
| `annual_holding_rate` | 0.25 | Elde tutma maliyeti: birim-hafta başına fiyat × 0.25 / 52 |
| `stockout_penalty_rate` | 0.5 | Kaybedilen her birim için kayıp marj: 0.5 × fiyat |
| `order_fixed_cost` | 0 | Sipariş başına sabit maliyet (kasıtlı olarak sıfır) |

Tedarik süresi iki senaryoda ölçüldü: **sabit** 1 hafta ve **rastgele** (eşit olasılıkla 1 veya 2 hafta). Hizmet düzeyleri 0.90, 0.95 ve 0.99'dur. Karşılaştırılan politikalar: `lgbm_ens`, `mmed_8`, `ma_8`, `croston_sba` tahminleriyle normal varsayımlı güvenlik stoku (nokta tahmin) ve artık yöntemiyle kantil tabanlı politika. Maliyet ve dolum oranı, test dönemindeki 100 ürün üzerinden hesaplanmıştır (`results/stok_maliyet.csv`).

**Sabit tedarik süresi (1 hafta)**

| Politika | Hedef servis | Toplam maliyet | Dolum oranı | Ort. eldeki stok |
|---|---:|---:|---:|---:|
| Nokta tahmin: lgbm_ens | 0.90 | 35,514 | 0.902 | 260.0 |
| Nokta tahmin: mmed_8 | 0.90 | 41,280 | 0.879 | 231.2 |
| Nokta tahmin: ma_8 | 0.90 | 35,364 | 0.906 | 287.5 |
| Nokta tahmin: croston_sba | 0.90 | 37,803 | 0.897 | 266.5 |
| Kantil: residual | 0.90 | 30,673 | 0.919 | 311.3 |
| Nokta tahmin: lgbm_ens | 0.95 | 29,466 | 0.928 | 324.7 |
| Nokta tahmin: mmed_8 | 0.95 | 33,924 | 0.910 | 295.9 |
| Nokta tahmin: ma_8 | 0.95 | 29,714 | 0.931 | 355.1 |
| Nokta tahmin: croston_sba | 0.95 | 30,765 | 0.925 | 333.5 |
| Kantil: residual | 0.95 | 23,452 | 0.956 | 479.3 |
| Nokta tahmin: lgbm_ens | 0.99 | 23,044 | 0.959 | 452.5 |
| Nokta tahmin: mmed_8 | 0.99 | 25,121 | 0.950 | 424.4 |
| Nokta tahmin: ma_8 | 0.99 | 23,690 | 0.959 | 488.2 |
| Nokta tahmin: croston_sba | 0.99 | 23,258 | 0.958 | 465.8 |
| Kantil: residual | 0.99 | 21,188 | 0.981 | 809.9 |

**Rastgele tedarik süresi (1 veya 2 hafta)**

| Politika | Hedef servis | Toplam maliyet | Dolum oranı | Ort. eldeki stok |
|---|---:|---:|---:|---:|
| Nokta tahmin: lgbm_ens | 0.90 | 56,461 | 0.832 | 215.4 |
| Nokta tahmin: mmed_8 | 0.90 | 62,700 | 0.809 | 190.2 |
| Nokta tahmin: ma_8 | 0.90 | 55,872 | 0.840 | 242.1 |
| Nokta tahmin: croston_sba | 0.90 | 59,713 | 0.826 | 225.3 |
| Kantil: residual | 0.90 | 47,695 | 0.863 | 258.7 |
| Nokta tahmin: lgbm_ens | 0.95 | 47,001 | 0.871 | 273.1 |
| Nokta tahmin: mmed_8 | 0.95 | 51,550 | 0.852 | 247.6 |
| Nokta tahmin: ma_8 | 0.95 | 46,392 | 0.877 | 302.7 |
| Nokta tahmin: croston_sba | 0.95 | 49,091 | 0.866 | 285.4 |
| Kantil: residual | 0.95 | 33,280 | 0.924 | 414.8 |
| Nokta tahmin: lgbm_ens | 0.99 | 35,223 | 0.920 | 390.7 |
| Nokta tahmin: mmed_8 | 0.99 | 37,383 | 0.911 | 365.3 |
| Nokta tahmin: ma_8 | 0.99 | 34,547 | 0.925 | 425.3 |
| Nokta tahmin: croston_sba | 0.99 | 35,625 | 0.918 | 407.0 |
| Kantil: residual | 0.99 | 24,582 | 0.970 | 734.5 |

**Bu tablo nasıl okunmalı (bağımsız denetim O1; [denetim_raporu_2.md](denetim_raporu_2.md)).** Tablodaki "kantil politikası %20 daha ucuz" sonucu (0.95, sabit tedarik: 23,452 ve 29,466) aynı **nominal** hizmet düzeyinde, ancak aynı stokta olmayan bir karşılaştırmadır:
- **Fark esas olarak stoktan geliyor.** Aynı nominal %95 hedefte kantil politikası ortalama 479 adet, nokta+normal 325 adet stok tutuyor (ortalama order-up-to 818 ve 654).
- **Kantil politikası hedefini tutturuyor, nokta+normal tutturamıyor.** Gerçekleşen döngü hizmet düzeyi nominal 0.90 / 0.95 / 0.99 için nokta+normalde 0.854 / 0.891 / 0.927, kantilde 0.896 / 0.945 / 0.983. Normal formül modelin eksik tahmin yanlılığını (Bias 0.76-0.95) düzeltmiyor.
- **Eşit stokta fark yok ya da nokta+normal biraz iyi.** Sabit tedarikte kantil politikasının stok düzeyinde (nokta eğrisi enterpolasyonla okunarak) maliyet kantil / nokta: 311 adet 30,673 / 30,646; 479 adet 23,452 / 22,334; 592 adet 21,456 / 20,352. Rastgele 1-2 hafta tedarikte iki politika eşit stokta neredeyse aynı (0.95: 33,280 / 33,488).
- **Kendi en iyi hizmet düzeylerinde.** Maliyet açısından en iyi düzey ≈ %99 (kritik oran 0.5 / (0.5 + 0.25 / 52) = 0.990). Her politika kendi en iyi düzeyinde çalıştırılınca sabit tedarikte kantil +%4 (21,016 ve 20,206; nokta politikasının optimumu ızgara sınırı 0.999'da), rastgele tedarikte −%12 (24,259 ve 27,624).
- **Duyarlılık.** Maliyet farkı parametrelere çok bağlı (stoksuzluk cezası 0.10-1.00 × elde tutma oranı 0.10-0.40 ızgarası; Δ = kantil / nokta − 1). SL 0.95'te sabit tedarikte Δ −%33 ile +%18 arasında değişiyor ve düşük ceza / yüksek elde tutma oranında işaret tersine dönüyor. Her politikanın en iyi hizmet düzeyinde sabit tedarik farkı 12 kombinasyonun 10'unda ±%6 içinde; kantil politikasının açık maliyet üstünlüğü yalnızca yüksek ceza / düşük elde tutma oranında ve belirsiz tedarikte görülüyor.
- **Sonuç.** Kantil politikasının değeri bedava bir maliyet düşüşü değil; (1) söz verilen hizmet düzeyinin gerçekten sağlanması (kalibrasyon) ve (2) tedarik süresi belirsizliğine dayanıklılıktır. "%20 daha ucuz" tek başına alıntılanmamalıdır.

Yorum (nötr):
- Sabit tedarik süresinde en düşük toplam maliyet her hizmet düzeyinde kantil politikasındadır (0.90: 30,673; 0.95: 23,452; 0.99: 21,188), fakat bu politika aynı zamanda daha yüksek dolum oranı ve daha fazla ortalama stok sağlar (0.95 düzeyinde 479 adet, `lgbm_ens` için 325); karşılaştırma aynı **nominal** hizmet düzeyindedir, aynı stokta ya da aynı dolum oranında değildir.
- Nokta tahmin politikaları arasında fark küçüktür: 0.95 düzeyinde `lgbm_ens` 29,466, `ma_8` 29,714, `croston_sba` 30,765 ve `mmed_8` 33,924. 0.99 düzeyinde dört nokta politikası 23,044 ile 25,121 arasındadır.
- Tedarik süresi belirsizleştiğinde tüm politikalarda dolum oranı düşer ve maliyet artar. Kantil politikası bu senaryoda da en düşük toplam maliyeti verir (0.95 düzeyinde 33,280; nokta politikalarda 46,392 ile 51,550 arası); burada fark yalnızca stoktan değil, tedarik belirsizliğinde nokta+normal formülün stoku yeterince artıramamasından da geliyor.
- Toplam maliyet sıralaması, maliyet parametrelerine bağlıdır (özellikle stoksuz kalma cezası ve elde tutma oranı). Bu karşılaştırmanın maliyet parametrelerine duyarlılığı `reports/denetim_raporu_2.md` içinde incelenmektedir.
- Sipariş sabit maliyeti sıfır olduğu için sipariş sıklığı maliyete yansımaz; bu, sık sipariş veren politikaları avantajlı kılabilir.

![Maliyet karşılaştırması](figures/maliyet_karsilastirma.png)

**Üretim tahmin dosyası (`make forecast`).** `results/forecast_next_4w.csv` artık haftalık q05 ... q95, 2 ve 3 haftalık toplam kantilleri ve iki tedarik süresi için hedef stok içerir: 1 hafta tedarik (koruma süresi 2 hf) `order_up_to_{90,95,99}`, 2 hafta tedarik (koruma süresi 3 hf, 3 haftalık toplam kantil) `order_up_to_{90,95,99}_l2`. %99 düzeyi için kalibrasyon havuzunda en az 500 ölçekli artık varsa deneysel q99 kullanılır, değilse normal kuyruk uzatması. Bu değişiklikler yalnızca tahmin CSV'sini ve arayüzü etkiler; yukarıdaki test sonuçları (`results/stok_maliyet.csv` vb.) eski normal kuyruk uzatmasıyla zaten çalıştırılmıştır ve değişmemiştir. 85123A için yeni değerler: 1 hafta tedarik S90 / S95 / S99 = 2,080 / 2,700 / 4,287 (eski S99: 3,861); 2 hafta tedarik 2,780 / 3,609 / 5,714.

## 12. Analizler

Ayrıntılar: [analiz_raporu.md](analiz_raporu.md) (sütun tanımları için [../docs/veri_sozlugu.md](../docs/veri_sozlugu.md)).

- **Segmentler:** Model kazancı zor segmentlerde toplanıyor: erratic ürünlerde `lgbm_ens` haftalık WAPE 58.3 (`mmed_8` 59.7); düşük hacimli üçte birde WAPE_4w 46.5 (`mmed_8` 53.5). Düzenli (smooth) ürünlerde model üstünlük sağlamıyor (WAPE 42.1; `croston_sba` 40.6).
- **Toptan payı:** Toptan siparişlerin payı arttıkça hata yükseliyor (`lgbm_ens` WAPE: düşük paylı 42.1, yüksek paylı 62.9); bu bir model seçiminden bağımsız gürültü tabanıdır.
- **Artık dağılımı:** Çarpıklık 3.72, fazla basıklık 26.6; normallik reddediliyor. Bu nedenle güvenlik stoku için kantil yaklaşımı gerekçelendirildi (bkz. 10).
- **Açıklanabilirlik (SHAP):** En büyük pay ürün kimliğinde (%19.1), ardından geçen yılın aynı dönem ortalaması (`ya_mean3`, %11.9) ve 4 haftalık medyan (`median_4`, %7.8) geliyor.

## 13. Arayüz

**Tasarım: "Depo Etiketi".** Hedef kullanıcı, Birleşik Krallık'ta hediyelik eşya satan küçük bir toptancının sahibi veya depo sorumlusudur. Ekranın tek işi, her pazartesi "bu hafta hangi üründen kaç adet sipariş etmeliyim?" sorusunu belirsizliğiyle birlikte cevaplamaktır. Görsel dil palet ve raf etiketlerinden gelir: sarı renk yalnızca "sipariş ver", kırmızı yalnızca "stoksuz kalma riski" anlamına gelir; belirsizlik mavi bir aralık olarak çizilir. Ayrıntılar: [tasarim/tasarim_felsefesi.md](tasarim/tasarim_felsefesi.md) ve [tasarim/tasarim_sistemi.md](tasarim/tasarim_sistemi.md).

**Streamlit uygulaması** (`make app`):
- **Sipariş fişi:** Seçilen ürün için bu haftaki sipariş adedi, eldeki stok ve hizmet düzeyi (90 / 95 / 99) girişine göre hesaplanan sonuçlar.
- **Talep grafiği:** Son haftalık gerçekleşen talep, 4 haftalık tahmin, %80 (q10–q90) ve %90 (q05–q95) aralık bantları ve hedef stok çizgisi.
- **Stok yelpazesi:** 4 haftalık Monte Carlo stok simülasyonunun p10–p90 bandı. Haftalık talep q05 ... q95 kuantillerinden (uçlarda normal kuyruk uzatmasıyla) ve haftalar arası Gauss kopula bağımlılığıyla (ardışık hafta artık korelasyonundan ρ ≈ 0.28, `results/mc_params.json`) örneklenir.
- **Sipariş listesi:** Tüm ürünlerin sipariş önerisi CSV olarak indirilebilir.
- **Veri yükleme:** Stok şablonu CSV olarak indirilir; kendi eldeki stok verisi `item_id, on_hand` sütunlarıyla yüklenebilir.

**"Stoksuz kalma olasılığı" kutusu ne demek?** Girilen eldeki stok ve önerilen sipariş verildiğinde, siparişin gelmesinden sonra (1 hafta tedarikte 2.-4. hafta, 2 hafta tedarikte 3.-4. hafta) **en az bir haftada talebin eldeki stoku aşma olasılığı**; 2.000 simülasyon yolundan hesaplanır. Yeni sipariş verilmediği varsayılır, bu yüzden son haftalar için olasılık hizmet düzeyinden (%5 / %10 risk) yüksek görünebilir. Tek haftanın en riskli olasılığı ya da hizmet düzeyinin kendisi değildir. Tahmin ufku 4 hafta olduğu için pencere 4. haftada biter. Doğrulama: ρ ≈ 0.28 ile 2 haftalık toplam talebin `order_up_to_95` değerini aşma olasılığı simülasyonda 100 ürünün tamamında yaklaşık %4.0 (hedef %5; bağımsız haftalarda %2.8), `order_up_to_90` için %10.7 (hedef %10). Yani simülasyon kuyruğu hafif muhafazakâr (biraz az) üretiyor. 2 hafta tedarik için 3 haftalık toplamda %3.2. Kopula korelasyonu dosyada yoksa arayüz 0.30 varsayar ve bunu belirtir.

![Arayüz tasarım maketi](tasarim/arayuz_tasarimi.png)

![Arayüz ekran görüntüsü](tasarim/arayuz_ekran_ana.png)

## 14. Sınırlamalar ve dürüst notlar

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
- **Havuzlanmış artıklar (denetim O4).** Ölçekli artık kuantilleri tüm ürünler için ortak (yalnızca ufka göre ayrı). Sonuç: düzenli (düşük değişkenlik katsayılı) ürünler fazla kapsanıyor (q95 isabeti düşük CV çeyreğinde 0.979; 58 üründe %100), oynak ürünler biraz az kapsanıyor (en yüksek CV çeyreğinde 0.925; 6 üründe < %80). Ortalama isabet hedefte (0.945). Düzenli ürünler fazla, oynak ürünler az stoklanıyor; ürün ya da CV tercili bazında ayrı havuz denenmedi.
- **Maliyet karşılaştırması.** Kantil politikasının "%20 daha ucuz" sonucu stok farkından geliyor, bkz. 11 ve [denetim_raporu_2.md](denetim_raporu_2.md).
- Tek veri seti, tek ülke (UK), 100 ürün, tek test penceresi. Genelleme iddiası yok.

## 15. Sonraki adımlar

1. **Dayanıklı `store_qty`:** toptan kalemleri dışlayan seri (ya da sipariş sayısı) ile mevsim oranını ve `ya_store_idx` özniteliklerini yeniden hesapla; yalnızca doğrulamada değerlendir.
2. **Ayrı toptan sipariş modeli:** normal talep ile toptan siparişi ayrı modelle; toptan kısım için sipariş olasılığı.
3. **Daha fazla ürün:** 100'ün ötesine, farklı talep sınıflarını da kapsayacak şekilde genişlet.
4. **Kaggle Store Item çapraz veri testi (Sprint 8):** ayrı bir kontrol seti olarak yapıldı (`make store-item`); sonuçlar [kontrol_seti_raporu.md](kontrol_seti_raporu.md) içinde. Kaggle verisi elle indirilir (bkz. README).
5. Doğrulama dönemini 2011-06-13'te bitirerek (embargo) K1'i gidermek, bir sonraki turda seçim yeniden başlayacağı için.
6. **Literatür taraması:** bölüm ekip tarafından yazılacak.

## 16. Yeniden üretim

```bash
make install       # bağımlılıklar
make data          # indir + temizle (data/processed/weekly.parquet, reports/veri_kalitesi.md)
make baselines     # temel yöntemler, doğrulama ve test
make validate      # model deneyleri ve topluluk seçimi (yalnızca doğrulama)
make test-stage    # test bir kez + şekiller
make quantile      # kantil tahminleri (doğrulama + test) ve stok maliyet tablosu
make analysis      # segment, artık normalliği ve SHAP analizi
make run           # uçtan uca akış (src.pipeline)
make forecast      # sonraki 4 hafta tahmini ve sipariş önerisi
make test          # pytest
make lint          # ruff
make demo          # internetsiz sentetik veriyle hızlı akış
```

Stok simülasyonu: `python -m src.inventory.simulate`. Şekilleri eğitim yapmadan kayıtlı tahminlerden yeniden çizmek için `make_from_predictions` (`src/make_figures.py`).
