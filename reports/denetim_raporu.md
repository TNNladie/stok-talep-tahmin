# Bağımsız denetim raporu: haftalık talep tahmini hattı

Tarih: 2026-12-12 · Dal: `yeniden-kurulum` · Kapsam: `src/data/clean.py`, `src/evaluation/*`, `src/models/baselines.py`,
`src/features/weekly.py`, `src/models/gbm.py`, `src/train_model.py`, `src/make_figures.py`, `results/*`, `reports/figures/*`.
Kod salt okunur incelendi. Denetim betikleri `/tmp/audit/` altında (`repro.py`, `metrics_sig.py`, `leak.py`,
`selection.py`, `clean_check.py`). `results/` dizinine hiçbir şey yazılmadı (yedekle karşılaştırıldı).

## 1. Özet karar

**Sonuçlar geçerli, birebir yeniden üretiliyor, sızıntı bulunmadı.** Kritik bulgu yok. Rapor dilinde bir düzeltme
gerekiyor: haftalık WAPE'deki kazanç (52.86 ve 53.38) testte **istatistiksel olarak anlamlı değil**. Anlamlı olan
kazanç, `mmed_8`'e karşı 4 haftalık toplam hatadaki (WAPE_4w) kazançtır.

| Önem | Bulgu |
|---|---|
| Kritik | Yok |
| Orta | O1. Haftalık WAPE kazancı testte anlamlı değil (DM p = 0.65). WAPE_4w kazancı `mmed_8`'e karşı anlamlı, ama testteki en iyi 4w temel yöntemi `croston_sba`'ya karşı anlamlı değil (p = 0.35). |
| Orta | O2. `store_qty`, tek seferlik toptan tasfiye siparişlerine karşı dayanıksız. 2010-09-27 haftasının 210 bin birimlik "zirvesinin" yarısı tek faturadan geliyor (524174). Bu yüzden `seasonal_ma_8`'in mevsim oranı, Eylül 2011 origin'lerinde 2.1'e çıkıyor ve testte WAPE 69.3'e düşüyor. Topluluğun %20'lik bileşeni bu yöntem. |
| Orta | O3. Topluluk ağırlıkları doğrulamada doğru şekilde seçildi. Ama `seasonal_ma_8`, 2010 doğrulama döneminde bir yıl öncesi verisi olmadığı için `ma_8` ile birebir aynı çalışıyor (val_WAPE_2010 ikisinde de 47.647). Yani mevsim bileşeni hiç Eylül zirvesinde sınanmadı. Testte tek başına LGBM (51.19) topluluktan (52.86) iyi. Bu bilgi test sonucundan geldiği için yapılandırma değiştirilmemeli, yalnızca raporlanmalı. |
| Küçük | K1. Doğrulama ve test hedef haftaları çakışıyor: 2011-07-18, 07-25, 08-01. Test satırlarının %8.8'i. |
| Küçük | K2. Ürün seçimi tüm dönemin verisini kullanıyor (hayatta kalma yanlılığı). Etkisi ölçüldü ve küçük (bkz. 3.1e). Belgelenirse kabul edilebilir. |
| Küçük | K3. `ufka_gore_hata.png`'de lejantta `mmed_8` iki kez geçiyor (en iyi test ve en iyi doğrulama temel yöntemi aynı). |
| Küçük | K4. `veri_kalitesi.md`'de 2010-09-27 zirvesi "mevsimsel" diye yorumlanıyor. Gerçekte tek bir toptan siparişten kaynaklanıyor. |
| Küçük | K5. `price` sütunu baştaki satışsız haftalarda `bfill` ile geleceğe bakıyor. Test çapalarında etkisi sıfır. |
| Küçük | K6. Temel yöntemlerin test sonuçları (`baselines_test.csv`, 13:00) model seçiminden önce üretilmiş. Seçim kodu bunları kullanmıyor, ama ilke olarak test bir kez açılmalı. |

## 2. Yeniden üretilebilirlik (Kontrol 3)

`/tmp/audit/repro.py`, `run_test` ile aynı çağrıları yapar (`parallel_backtest`, BASELINES + `final_forecaster()`) ve
çıktıları `/tmp/audit`'e yazar. Süre: test 42 sn, doğrulama 41 sn.

- `predictions_test.parquet`: 68 000 satır, **en büyük |tahmin farkı| = 0.0**. `predictions_validation.parquet`:
  116 000 satır, fark 0.0.
- `model_comparison_test.csv` ve `_validation.csv` tabloları üç ondalığa kadar aynı.
- `results/` yedekle karşılaştırıldı. Yalnızca diğer ajanın sonradan eklediği `forecast_next_4w.csv` ve
  `stok_simulasyonu.csv` farklı. Denetim hiçbir dosyayı değiştirmedi.

## 3. Bulgular, kontrol bazında

### 3.1 Sızıntı (Kontrol 1)

| Alt kontrol | Sonuç | Kanıt |
|---|---|---|
| (a) Çapa t öznitelikleri yalnızca ≤ t | Geçti | 100 ürün × 77 çapa × 4 ufuk için tüm veriyle ve 2011-07-11'de kesilmiş veriyle hesaplanan öznitelik farkı 0.0. Ayrıca 3 çapada (2010-09-06, 2011-01-03, 2011-05-02) "≤ t'de kes" testinde fark 0.0. |
| (a') Uçtan uca bozma | Geçti | origin 2011-07-11'den sonraki tüm satırlarda qty, n_orders, n_customers, price ve store_qty × U(0, 20) yapıldı. `lgbm_ens` tahminlerinde fark 0.0 (y'ler değişti). |
| (b) Eğitimde t+h ≤ origin | Geçti | max(anchor+h) = 2011-07-11 = origin. İhlal 0, 29 400 satır. Kodda da assert var (`weekly.py:167`). |
| (c) Future çerçevesinde hedef sütunu | Geçti | `y` ya da `qty` sütunu yok. `anchor` tek değer = origin. |
| (d) Yıl öncesi hizalama | Geçti | `ya_qty`, qty(hedef − 52) ile birebir aynı (fark 0). En geç kullanılan hafta hedef − 51, yani çapanın en az 47 hafta öncesi (max = −329 gün). |
| (e) Tüm dönem istatistikleri | Kısmen | `is_bulk`, `bulk_share`, `demand_class` ve `cv2` tüm dönemi kullanıyor, ama model ya da öznitelik kodunda kullanılmıyor (grep: yalnızca `make_figures.py:64` örnek seçimi). `_naive_scale` (MASE) origin'e kadarki geçmişi kullanıyor (elle doğrulandı: 67.988 = 67.988). Global kantil yok. |

**(e) Ürün seçimi yanlılığı, ölçüm** (`/tmp/audit/selection.py`). Seçim, yalnızca ilk test origin haftasının sonuna kadarki
veriyle (< 2011-07-18) tekrarlandı:

- Mevcut listeyle örtüşme **95/100**. Yeni girenler: 21559, 21868, 22297, 48185, 71459.
- Test döneminde sıfır hafta payı: noktasal seçimle eklenen ürünlerde %10, çıkarılanlarda %1, ortak ürünlerde %1.4.
  Yani tüm dönem seçimi, testte talebi sönen ürünleri dışarıda bırakıyor.
- Noktasal seçimle test sonuçları: `lgbm_ens` WAPE 53.18 / WAPE_4w 38.10, `mmed_8` 53.61 / 41.85, `croston_sba`
  54.54 / 39.61. Mevcut sonuçlar: 52.86 / 37.74 ve 53.38 / 41.83.
- Etki tüm yöntemlerde +0.2 ile +0.5 WAPE puanı, yani mutlak hatalar biraz iyimser. Model ile temel yöntem arasındaki
  fark korunuyor (0.52 → 0.43 puan). Sıralama değişmiyor.
- 2010-08-30 kesimiyle örtüşme 78/100. İlk doğrulama döneminin ürün evreni belirgin biçimde farklı olurdu.
- Karar: belgelenirse kabul edilebilir. Raporda "ürün evreni tüm dönemden seçildi, mutlak WAPE yaklaşık 0.3 puan iyimser
  olabilir" notu yeterli.

### 3.2 Seçim disiplini (Kontrol 2)

- Zaman damgaları (UTC):
  - deney önbelleği 13:04–13:15
  - `model_experiments.csv` 13:16:46
  - `gbm.py` (FINAL_CONFIG) 13:16:53
  - `predictions_validation` 13:17:31
  - `predictions_test` 13:18:04
  - `make_figures.py` 13:18:22
- FINAL_CONFIG, deney kaydından sonra ve testten önce yazılmış. Test bir kez çalıştırılmış. Önbellekte test tahmini
  yok.
- `run_validation` ve `log_blends` yalnızca doğrulama origin'lerini kullanıyor (`train_model.py:156, 184-199`). Topluluk
  ağırlıkları yalnızca iki aday arasından doğrulamada seçilmiş. FINAL_CONFIG'teki rakamlar (49.83 / 35.82) deney
  kaydıyla aynı. Kural uygulanmış.
- Temel yapılandırma `d_all_5seeds` (50.336). Aslında `d_all_5seeds_winsor` (50.286) ve `d_nolags_5seeds` (50.308)
  biraz daha iyiydi. Fark gürültü düzeyinde ve seçim testten etkilenmiş görünmüyor.
- K6: `baselines_test.csv` model çalışmasından önce mevcuttu. Seçilen bileşenler (`mmed_8`, `seasonal_ma_8`) doğrulamada
  da en iyi iki temel yöntem olduğu için bir etki izi yok.
- K1: Doğrulamanın son origin'i 2011-07-04 ve hedefleri 07-11 ile 08-01 arası. Test hedefleri 07-18'de başlıyor, yani
  3 hedef haftası iki kümede ortak.

### 3.3 Ölçüt doğruluğu (Kontrol 4)

`metrics_sig.py`, metrik modülünü çağırmadan numpy ile yeniden hesap yapar. WAPE = 100·Σ|e|/Σy, Bias = Σp/Σy,
MASE = ort(|e|/scale), WAPE_4w = (origin, ürün) toplamları üzerinden hesaplanır.

- Her iki dönemde ve 10 modelin tamamında MAE, RMSE, WAPE, Bias, MASE ve WAPE_4w için CSV'yle en büyük fark 0.000.
- NaN y yok (test 6 800 satır/model, doğrulama 11 600).
- Topluluk özdeşliği doğrulandı. lgbm = (ens − 0.2·mmed − 0.2·sma)/0.6 ile geri çıkarılan LGBM üyesinin doğrulama
  WAPE'si 50.336. Bu, `d_all_5seeds` ile birebir aynı.

### 3.4 Veri temizliği (Kontrol 5)

- **Eşleşen 5 iptal**: hepsi aynı müşteri, ürün ve miktar ile iptal zamanı ≥ satış zamanı kuralına uyuyor.
  - 508095/20975 ×500 → C508132 (2 saat sonra)
  - 495077/85123A ×6 → C496000
  - 526965/47567B ×3 → C527020
  - 504707/84078A ×8 → C505383
  - 507915/84949 ×6 → C508619
- Büyük tasfiye çiftleri de doğru eşleşiyor: 581483 ×80 995 → C581484 ve 541431 ×74 215 → C541433.
- Hiçbir anahtarda iptal edilen satış sayısı iptal sayısını aşmıyor. Bire bir kural tutuyor.
- **Eşleşmeyen 5 iptal**: hepsinde miktar tutmuyor ya da önceki satış veri dışında.
  - C569117 (−2; önceki satış 6)
  - C533307 (−1; 4)
  - C548495 (−1; 4)
  - C549530 (−1; 24)
  - C491002 (−4; veri başlangıcından önceki satış)
- İptallerin sınıflaması (17 914 satır):
  - miktar farklı, önceki satış var: 9 710 satır, 46 479 birim
  - birebir anahtar mevcut: 6 346
  - önceki satış veri dışında: 1 530 satır, 12 276 birim
  - müşterisiz: 328 satır, 3 447 birim
- Kısmi iptaller satış tablosundan düşülmüyor: yaklaşık 46 bin birim, geçerli satışların %0.4'ü. Belgelenmiş, kabul
  edilebilir.
- **Haftalık toplam, ham parquet'ten elle hesaplandı** (tekrarlar atıldı; C/A faturaları, price ≤ 0 ve qty ≤ 0 çıkarıldı;
  eşleşen iptaller düşüldü):

  | Ürün | Hafta | Elle hesap | `weekly.parquet` |
  |---|---|---:|---:|
  | 85123A | 2010-11-15 | 844 − 1 = 843 | 843 |
  | 85123A | 2011-09-05 | 407 − 12 = 395 | 395 |
  | 21212 | 2010-03-01 | 954 | 954 |
  | 21212 | 2011-10-24 | 449 | 449 |

- Kısmi haftalar: ham veri 2009-12-01 (Salı) ile 2011-12-09 (Cuma) arası. Tablo 2009-12-07 ile 2011-11-28 arası,
  104 tam hafta. Baş ve son atılmış.
- Yılbaşı: `store_open_days` 2009-12-28 ve 2010-12-27 haftalarında 0, 2009-12-21'de 3, 2010-12-20'de 4. Açık gün
  dağılımı {0: 2, 3: 1, 4: 4, 5: 8, 6: 89}.
- K4 / O2: 2010-09-27 haftasının `store_qty` değeri 210 229. Bunun 106 bin birimi `is_bulk` satırlardan, ağırlıkla
  tek bir faturadan geliyor (524174, müşteri 13687; birim fiyatları 0.07–0.13 olan tasfiye kalemleri). Toptan kalemler
  çıkarılınca hafta 103 991 birim, 2010 medyanı 75 374. Bu bir mevsimsel zirve değil.

### 3.5 İstatistiksel anlamlılık (Kontrol 6)

Yöntem:
- Kayıp farkı origin düzeyinde toplandı (d_o = Σ|e_A| − Σ|e_B|).
- Diebold-Mariano: Newey-West HAC (gecikme 3), Harvey-Leybourne-Newbold düzeltmesi, h = 4, t(T−1) dağılımı.
- Hareketli blok bootstrap: origin'ler üzerinde, blok uzunluğu 4 (ufuk çakışması), 4 000 tekrar.
- Ek olarak ürün kümeli bootstrap ve Wilcoxon testi.
- Fark = WAPE_A − WAPE_B (negatifse model daha iyi).

**Test (17 origin)**

| Karşılaştırma | Ölçüt | Fark | Blok bootstrap %95 GA | DM-HLN p | Ürün bootstrap %95 GA | Origin kazanımı |
|---|---|---:|---|---:|---|---|
| lgbm_ens − mmed_8 | WAPE | −0.52 | [−1.63, +1.78] | 0.65 | [−1.70, +0.68] | 12/17 (Wilcoxon p = 0.16) |
| lgbm_ens − mmed_8 | WAPE_4w | **−4.10** | **[−5.14, −2.82]** | **0.0003** | [−5.71, −2.36] | 16/17 |
| lgbm_ens − croston_sba | WAPE | −1.17 | [−3.66, +2.58] | 0.56 | [−2.54, −0.03] | 12/17 |
| lgbm_ens − croston_sba | WAPE_4w | −1.68 | [−4.30, +0.92] | 0.35 | [−3.41, −0.05] | 11/17 |

**Doğrulama (29 origin)**

| Karşılaştırma | Ölçüt | Fark | Blok bootstrap %95 GA | DM-HLN p |
|---|---|---:|---|---:|
| lgbm_ens − mmed_8 | WAPE | −1.28 | [−1.95, −0.41] | 0.013 |
| lgbm_ens − mmed_8 | WAPE_4w | −2.78 | [−3.81, −1.62] | 0.0003 |

Yorum:
- Haftalık WAPE'de model testte `mmed_8`'den ayırt edilemiyor.
- 4 haftalık toplamda `mmed_8`'e karşı fark anlamlı ve büyük. Bunun önemli kısmı `mmed_8`'in sistematik eksik
  tahmininden geliyor (Bias 0.73; modelde 0.86).
- `croston_sba` testte en iyi WAPE_4w temel yöntemi (39.42). Modelin ona karşı 1.7 puanlık üstünlüğü zaman boyutunda
  anlamlı değil. Ürün kümeli bootstrap sınırda anlamlı gösteriyor, ama origin'ler arası bağımlılığı yok saydığı için
  iyimser.

### 3.6 Şekiller (Kontrol 7)

| Dosya | Durum |
|---|---|
| `model_karsilastirma.png` | Etiketler okunaklı. Rakamlar `model_comparison_test.csv` ile aynı (52.9/37.7, 53.4/41.8, 54.0/39.4 …). Sorun yok. |
| `ufka_gore_hata.png` | Değerler `by_h_test.csv` ile aynı (51.05 → 54.29; mmed_8 51.66 → 54.61). **K3**: lejantta `mmed_8` iki kez geçiyor ve turuncu ile yeşil çizgi üst üste biniyor (`make_figures.py:107-109, 148`). y ekseni 51'den başlıyor; farkı görsel olarak büyütüyor, eksen notu önerilir. |
| `magaza_toplam.png` | Etiketler doğru. Model çoğu hafta gerçeğin altında (Bias 0.86 ile tutarlı). Sorun yok. |
| `tahmin_ornekleri.png` | Okunaklı. İlk panelin lejantı veri çizgisinin bir kısmını örtüyor. Yeşil (h = 1..4) ile mavi (h = 1) çizgiler testte büyük ölçüde üst üste. Küçük. |
| `ozellik_onemi.png` | Okunaklı. `item_id` gain'in %35'i. Bu, son test origin'indeki tek modele ait; başlık bunu belirtiyor. Sorun yok. |
| `stok_dengesi.png` | Diğer ajanın çıktısı, kapsam dışı. |

## 4. Düzeltme önerileri

1. **(O1) Rapor dili.** "Model testte en iyi temel yöntemi geçti" yerine şunu yazın: "4 haftalık toplam hatada `mmed_8`'e
   göre 4.1 puan, anlamlı (DM p < 0.001, %95 GA [−5.1, −2.8]). Haftalık WAPE'de fark 0.5 puan, anlamlı değil. En iyi
   4w temel yöntemi `croston_sba`'ya karşı 1.7 puan, anlamlı değil." Testi sınırlayan etken 17 origin.
2. **(O2) Dayanıklı mağaza serisi.** `clean.py:221`'de `store_qty`'nin yanına toptan kalemleri dışlayan bir seri
   (örneğin `store_qty_robust`) ya da sipariş sayısı (`store_orders`) ekleyin. Eşik noktasal olmalı: genişleyen pencere
   kantili ya da sabit bir adet eşiği. `seasonal_ma` (`baselines.py:148-156`) ve `ya_store_idx` / `store_mean_*` için
   bunu kullanın. Değişikliği yalnızca doğrulamada değerlendirin; testteki 69.3 değeri gerekçe olarak kullanılmamalı.
3. **(O3) Rapor notu ekleyin.** `seasonal_ma_8` 2010 doğrulama döneminde `ma_8` ile özdeş; mevsim bileşeni ilk kez
   testte devreye giriyor. Testte tek başına LGBM 51.19 / 36.58 (Bias 0.80). Bunu "test sonrası gözlem" olarak
   raporlayın, FINAL_CONFIG'i değiştirmeyin.
4. **(K1) Embargo.** Doğrulama dönemini 2011-06-13'te bitirin. Böylece son hedef 2011-07-11 olur ve test hedefleriyle
   çakışmaz. Alternatif: raporda çakışmayı belirtin.
5. **(K2) Ürün seçimi notu.** `veri_kalitesi.md`'ye tüm dönem seçimi uyarısını ve ölçülen etkiyi (95/100 örtüşme,
   yaklaşık +0.3 WAPE) ekleyin. İsteğe bağlı: seçimi 2011-07-17'ye kadarki veriyle yapın (`select_items(lines[lines.date <= kesim])`).
6. **(K3)** `fig_ufuk`'ta `best_val == best` ise üçüncü çizgiyi çizmeyin ya da en iyi doğrulama *modelini* çizin.
7. **(K4)** `clean.py:326-327`'deki "mevsimsel zirve" cümlesini düzeltin; zirve haftasının toptan payını yazdırın.
8. **(K5)** `clean.py:219`: `bfill`'i kaldırın; baştaki NaN fiyatlar `_anchor_matrices` içinde zaten NaN kalabilir.
9. Küçük netlik düzeltmesi: `weekly.py:79`'daki `scale = mean_13 + 1` sütunu kullanılmıyor (FINAL, `mean_26 + 1`
   kullanıyor). Karışıklığı önlemek için kaldırın ya da yorumunu düzeltin.
