# Bağımsız denetim raporu 2: olasılıksal tahmin, stok maliyeti ve arayüz

Tarih: 2026-12-12 · Dal: `yeniden-kurulum` · Denetlenen: `src/models/quantile.py`, `src/inventory/{policy,simulate}.py`,
`src/pipeline.py --forecast`, `app/streamlit_app.py`, `src/ui/logic.py`, `app/theme.css`, `tests/test_app.py`,
`src/analysis.py` ve ilgili `results/` / `reports/` çıktıları. Denetim kodu: `/tmp/audit2/*.py` (repo dışında; repo'da yalnızca bu dosya yazıldı).

## Karar

**Teknik olarak sağlam, sızıntı yok; maliyet iddiası ise yeniden yazılmalı.**

- Kuantil kalibrasyonunda **sızıntı yok**. Bunu kodda ve üç ampirik bozma deneyinde doğruladım. Yöntem seçimi yalnızca doğrulamada yapılıyor.
  Raporlanan test metrikleri bağımsız hesapla birebir çıkıyor. Kuantiller monoton ve negatif değil.
- Maliyet simülasyonu iki politikaya **aynı koşulları** veriyor: talep, tedarik süresi çekilişleri, fiyat, gözden geçirme zamanı ve
  P = 2 hafta. Normal politikanın σ değeri doğrulamadan alınıyor.
- Buna karşın **"%95 hizmet düzeyinde maliyet −%20" iddiası yanıltıcı**. Kuantil politikası aynı nominal düzeyde %48 daha fazla stok tutuyor.
  **Eşit ortalama stokta** nokta+normal politikası sabit tedarik senaryosunda aynı ya da daha iyi karşılama ve maliyet veriyor.
  Her politika kendi en iyi hizmet düzeyinde çalıştırılınca sabit senaryoda kuantil politikası %4 **daha pahalı**, belirsiz senaryoda %12 daha ucuz.
  Kuantil politikasının gerçek üstünlüğü kalibrasyonda: nominal %95 hedefte gerçekleşen döngü hizmet düzeyi 0.945, normal politikada 0.891.
  Maliyet farkı daha iyi bir tahminden değil, daha çok stoktan geliyor.
- Arayüzde iki orta düzey mantık sorunu var: 2 haftalık tedarikte hedef stok düşüyor, "stoksuz kalma olasılığı" ise anlamsız biçimde düşük çıkıyor.
- Testler: `pytest -q tests/test_app.py` **7/7 geçti**, tam `pytest -q` **43/43 geçti**, `ruff check src app tests` **temiz**.

## Bulgular

### Kritik
Yok. Sızıntı, test setine dayalı seçim ya da hesap hatası bulunmadı.

### Orta

**O1. Maliyet karşılaştırması eşit stokta yapılmıyor; "−%20" stok farkından geliyor.** Kod: `src/inventory/simulate.py:254-303` (`compare_costs`) ve `results/stok_maliyet.csv`.
- Aynı nominal hizmet düzeyinde (0.95, sabit senaryo) stoklar farklı. Ortalama eldeki stok kuantil politikasında 479, `lgbm_ens` nokta+normal politikasında 325.
  Ortalama order-up-to değerleri 818 ve 654. Tahmin dosyasında kuantil S / nokta S oranının medyanı 1.35.
- Gerçekleşen döngü hizmet düzeyi P(2 haftalık talep ≤ S) farklı. Nominal 0.90/0.95/0.99 için nokta politikasında 0.854/0.891/0.927, kuantil politikasında 0.896/0.945/0.983.
  Yani kuantil politikası hedefini tutturuyor, nokta politikası tutturamıyor. Bunun ana nedeni modelin eksik tahmin yanlılığı (Bias 0.76-0.95).
  Normal formülü yanlılığı düzeltmiyor. Doğrulamada 2 haftalık hata std / (√2·h1 std) = 1.06, yani hatalar arası korelasyon küçük bir etken.
- Eşit stoktaki karşılaştırmada nokta politikası eğrisini kuantil politikasının stok düzeyinde enterpolasyonla okudum (sabit senaryo, temel parametreler):

  | Kuantil SL | Ort. stok | Karşılama: kuantil / nokta | Maliyet £: kuantil / nokta |
  |---|---:|---|---|
  | 0.90 | 311 | 0.919 / 0.923 | 30,673 / 30,646 |
  | 0.95 | 479 | 0.956 / 0.963 | 23,452 / 22,334 |
  | 0.97 | 592 | 0.969 / 0.975 | 21,456 / 20,352 |

  Belirsiz 1-2 hafta senaryosunda iki politika eşit stokta neredeyse aynı. Örneğin SL 0.95'te: 33,280 / 33,488.
- En iyi hizmet düzeyi tartışılmıyor. Kritik oran 0.5 / (0.5 + 0.25/52) = 0.990, yani maliyet açısından en iyi düzey ≈ %99.
  %95'te karşılaştırma yapmak, daha çok stok tutan politikayı kayırıyor. SL ızgarasını {0.80 … 0.999} alıp her politikada en düşük maliyeti seçtim:
  sabit senaryoda nokta 20,206 (SL 0.999, ızgara sınırı), kuantil 21,016 (SL 0.98) → kuantil **+%4**.
  Belirsiz senaryoda nokta 27,624, kuantil 24,259 → kuantil **−%12**.
- **Öneri.** Raporda "aynı nominal hedefte kuantil politikası hedefi tutturur, nokta+normal tutturamaz" denmeli. Bunun yanına
  maliyet-stok eğrisi (eşit stokta karşılaştırma) ve her politikanın en iyi SL'deki maliyeti eklenmeli. "−%20" tek başına verilmemeli.
  İsteğe bağlı: nokta+normal politikasına yanlılık düzeltmesi eklenirse karşılaştırma daha adil olur.

**O2. Arayüzde 2 haftalık tedarik seçilince hedef stok çoğu üründe düşüyor.** Kod: `src/ui/logic.py:29-39`, caption'da `app/streamlit_app.py:131-134`.
- 1 haftalık tedarikte hedef stok kuantil tabanlı (P = 2 hf). 2 haftalık tedarikte ise normal yaklaşımla hesaplanıyor (`recommend`, P = 3 hf, σ = h1 std).
- Daha uzun koruma süresine rağmen hedef stok düşüyor: %95'te ürünlerin **%68**'inde, %99'da **%89**'unda (medyan oran 0.91 ve 0.77).
  Örneğin 85123A'da hedef stok 2,700'den 2,568'e iniyor.
- Bu, O1'deki düşük kalibrasyonun arayüze yansıması. Kullanıcı açısından mantıksız bir sonuç.
- **Öneri.** 3 haftalık toplam kuantillerini (`TOTALS = (2, 3, 4)`) de üretip aynı kuantil politikasını kullanın.
  Geçici çözüm: 2 haftalık hedefi en az 1 haftalık hedef kadar alın, ya da `total_2w` + 1 hafta kuantillerini temkinli biçimde birleştirin.

**O3. Arayüzdeki "Stoksuz kalma olasılığı" hizmet düzeyiyle tutarsız ve çoğunlukla ≈ 0.** Kod: `app/streamlit_app.py:73, 393, 398-406` ve `src/inventory/simulate.py:341-381`.
- **Kuyruk kırpılıyor.** Haftalık örnekleme yalnızca q10/q50/q90'dan yapılıyor. Ters CDF q90'ın üstünde doğrusal uzatılıp u = 1'de kesiliyor.
  Bu yüzden en büyük talep ≈ q90 + 0.25·(q90 − q50) oluyor. Örnek: {100, 500, 1150} için örneklenen en büyük değer 1,312.
- **Haftalar bağımsız örnekleniyor.** 85123A'da MC'nin 2 haftalık toplam q95 değeri 2,070, model kuantili 2,700. Bu yüzden MC'de P(2 hf talep > S95) = 0.
- **Anlamı belirsiz.** Gösterilen değer, sipariş geldikten sonraki haftaların en yüksek haftalık olasılığı. Varsayılan eldeki stok 0 iken ilk hafta talebi tamamen kayboluyor ama gösterilmiyor.
  Sonraki gözden geçirme siparişleri de simülasyona dahil değil.
- Tüm ürünlerde eldeki stok 0 iken gösterilen değer: SL %95 / 1 hf'de medyan %1.8 (ürünlerin %98'i "Düşük risk"), SL %99'da %0.
  SL %90 / 1 hf'de ise medyan %10.7, çünkü 3-4. haftalarda yeniden sipariş yok. Etiket hedeflenen %5/%10 riskle uyuşmuyor.
- **Öneri.** Haftalık q05/q95'i de tahmin dosyasına yazın ve kuyrukları normal/üstel uzatın, ya da doğrudan `total_2w` kuantillerinden
  P(D_P > S) = 1 − F(S) değerini gösterin. Metni "koruma süresi boyunca stoksuz kalma (döngü) olasılığı" olarak netleştirin.

**O4. Artıklar ürünler arasında havuzlanıyor; ürün bazında kalibrasyon dengesiz (ölçek hatası değil).** Kod: `src/models/quantile.py:177, 182`.
- Ölçekli artık kuantilleri tüm ürünler için ortak (yalnızca ufka göre ayrı). Ürün bazında test q95 isabeti (2 hf toplam) şöyle:
  ortalama 0.945, medyan 1.00; **58 üründe %100**, 6 üründe < %80.
- Değişkenlik katsayısının (CV) çeyreklerine göre isabet düşük CV'de 0.979, en yüksek CV'de 0.925. Düzenli ürünler fazla, düzensiz ürünler az stoklanıyor.
- **Öneri.** Ölçeği oynaklığa göre seçin (ör. ürün std'si) ya da talep sınıfı / CV tercili bazında ayrı havuz kullanın.

### Küçük

- **K1. Türkçe binlik ayracı sessizce yanlış okunuyor** (`src/ui/logic.py:98`). `"1.240"` değeri **1.24** olarak kabul ediliyor ve hata verilmiyor.
  `"1.240,5"` ise doğru biçimde reddediliyor. Öneri: tam sayı dışı değerde uyarı verin, ya da noktayı binlik ayracı olarak yorumlayın; şablonda örnek gösterin.
- **K2. Metin bir hafta kaydırılmış** (`app/streamlit_app.py:420`). Arayüzde "{lead}. haftanın başında gelir" yazıyor. Kodda sipariş `w == lead` indeksinde,
  yani 1 haftalık tedarikte **2. haftanın başında** (1. hafta talebinden sonra) geliyor.
- **K3. %99 hedefi normal kuyruk uzatmasıyla hesaplanıyor** (`src/inventory/policy.py:59-74`). Analiz raporu sağ kuyruğun ağır olduğunu söylüyor (q99 = 3.93σ, normalde 2.33σ).
  Test döngü hizmet düzeyi 0.983 (hedef 0.99). Artık yöntemi ampirik havuza sahip olduğundan q99 doğrudan `np.quantile` ile üretilebilir.
- **K4. `make run` / `src/pipeline.py:35-45` kuantil aşamalarını çalıştırmıyor.** `simulate.run` yalnızca dosya varsa maliyet tablosu üretiyor; eski kuantil çıktıları sessizce kullanılabilir.
  Öneri: `run_full` içinde `qmod.run_validation()` ve `qmod.run_test()` çağrılsın, ya da dosya tarihleri kontrol edilsin.
- **K5. Başlangıç stoku her politikada kendi S değerine eşit** (`simulate.py:97-98`). Tasarım gereği simetrik, ancak kuantil politikasına 1. haftada daha fazla "bedava" stok veriyor.
  Etkisi küçük; ısınma haftası eklenip ölçümden çıkarılabilir.
- **K6. Seçim kanıtı sınırlı.** `quantile_validation.csv` dosyası 13:40:26'da, `quantile_test.csv` 13:40:33'te yazılmış; seçim kodu yalnızca doğrulamaya bakıyor
  (`quantile.py:229-244, 306`). Daha önce test çalıştırılmadığı dosya tarihinden kanıtlanamaz. Ancak sonuç sağlam: haftalık pinball'da residual 0.1640, lgbm 0.1641 (eşit).
  Residual 2/4 haftalık pinball'da ve tüm kapsama oranlarında da açıkça daha iyi.
- **K7. Bir toplam satırında oran sonsuz.** `total_2w` medyanı / haftalık medyanların toplamı oranı medyanda 1.06, %95'te 1.18.
  Bir satırda (84029E, 2011-07-11) haftalık medyanlar 0'a kırpıldığı için oran ∞. Bu bir hata değil, 0'a kırpmanın beklenen sonucu.
  Toplam q95 her satırda haftalık q95'lerin toplamından küçük (alt-toplamsal); bu tutarlı.
- **K8. Erişilebilirlik.** Risk rengin yanında metin etiketiyle de veriliyor (`risk_label`). Yazılar ≥ 12 px, grafik yazı tipi 12 px.
  `theme.css` içinde odak (focus) göstergesi ya da `prefers-reduced-motion` tanımı yok (Streamlit varsayılanları geçerli). Bant grafiklerinde %90 aralığı yok (metinde belirtiliyor).

## Doğrulanan noktalar (kanıt)

1. **Sızıntı yok.**
   - Haftalık artıklar yalnızca `week <= o` ile, toplamlar yalnızca `origin + k hf <= o` ile filtreleniyor (`quantile.py:177, 182`).
   - Ampirik deney: origin 2011-07-11 ve 2011-09-05 için havuzdaki `week > o` satırlarının y ve pred değerlerini rastgele bozdum (7,400 / 4,200 satır).
     O origin'deki haftalık ve toplam kuantillerdeki fark **0.0** çıktı. Kontrol olarak `week <= o` satırlarını bozunca fark 2,509 oldu.
   - Test tahminleri havuzdan çıkarılınca doğrulama çıktıları değişmiyor (fark 0.0).
   - Kalibrasyon nokta modeli origin 2010-06-14'te `week > o` ham verisi (qty, sipariş, müşteri, fiyat, mağaza) bozularak yeniden eğitildi; tahmin farkı **0.0**.
     Kayıtlı kalibrasyon tahminleri bire bir yeniden üretildi.
   - Kalibrasyon hedefleri (en geç 2010-09-20) doğrulama hedefleriyle çakışıyor, ancak filtre sayesinde yalnızca gözlenmiş haftalar kullanılıyor.
   - İlk doğrulama origin'inde havuz büyüklüğü h = 1..4 için 1,700 / 1,600 / 1,500 / 1,400.
   - Test sırasında havuza test dönemi gerçekleşmeleri ekleniyor (sızıntı değil, çevrimiçi kalibrasyon). Havuz doğrulamada dondurulsa bile sonuç neredeyse aynı: maliyet 23,407 (mevcut 23,452).
2. **Metrikler bağımsız hesapla aynı çıkıyor.**
   - Haftalık: pinball 0.1706, kapsama %80 = 0.7882, %90 = 0.8897.
   - 2 hf toplam: 0.1365 / 0.790 / 0.8865. 4 hf toplam: 0.1184 / 0.7724 / 0.8818.
   - Kuantil isabet oranları hedefe yakın (haftalık q50 = 0.523, q95 = 0.949). Monoton ✓, negatif değil ✓. q05 = 0 satır payı %46.
   - Kayıtlı test parquet'leri koddan bire bir yeniden üretildi.
3. **Simülasyon koşulları adil.**
   - Aynı `actual` talebi ve aynı fiyat kullanılıyor. Tedarik süresi çekilişleri ortak: aynı tohum ve aynı ürün listesi (`simulate.py:54-62, 86`).
   - Gözden geçirme haftalık. Koruma süresi iki politikada da 2 hafta (h1 + h2; sipariş k+1'de gelir).
   - σ, doğrulama h = 1 artıklarından alınıyor (`simulate.py:22-28`). Son h = 1 hedef haftası 2011-07-11, yani ilk test hedefinden önce.
4. **Duyarlılık analizi (sabit / belirsiz senaryo).** Dinamikler maliyet oranından bağımsız olduğu için simülasyonu bir kez çalıştırıp maliyeti yeniden ağırlıkladım.
   Δ = kuantil / nokta − 1:

   | ceza \ elde tutma | SL 0.95 Δ (sabit) | En iyi SL Δ (sabit) | SL 0.95 Δ (belirsiz) | En iyi SL Δ (belirsiz) |
   |---|---|---|---|---|
   | 0.10 / 0.10, 0.25, 0.40 | −9%, +9%, +18% | +4%, −1%, −1% | −22%, −6%, +4% | +1%, −2%, −2% |
   | 0.25 / 0.10, 0.25, 0.40 | −23%, −9%, −0% | +2%, +4%, +1% | −31%, −22%, −14% | −18%, +1%, +1% |
   | 0.50 / 0.10, 0.25, 0.40 | −30%, **−20%**, −13% | −11%, **+4%**, +4% | −35%, −29%, −24% | −37%, −12%, −3% |
   | 1.00 / 0.10, 0.25, 0.40 | −33%, −28%, −23% | −30%, −6%, +2% | −37%, −34%, −31% | −51%, −31%, −18% |

   SL 0.95'teki sıralama düşük ceza / yüksek elde tutma oranında tersine dönüyor. En iyi SL'de sabit senaryoda fark 12 kombinasyonun 10'unda ±%6 içinde.
   Kuantil politikasının açık üstünlüğü yalnızca yüksek ceza / düşük elde tutma oranında ve belirsiz tedarikte görülüyor. Bu durumda nokta politikasının en iyi SL'si ızgara sınırına (0.999) dayanıyor,
   yani normal formülü stoku yeterince artıramıyor. Ham sonuçlar: `/tmp/audit2/sensitivity.csv` ve `/tmp/audit2/frontier.csv`.
5. **Güvenlik stoku makul (ölçek hatası yok).**
   - 85123A için S95 = 2,700 ve 2 haftalık medyan 1,022 (sonraki 4 hafta tahmini). Geçmişte 2 haftalık talebin %95 yüzdeliği son 52 haftada 2,655, son 26 haftada 2,682.
   - Testte bu ürünün gerçekleşen en büyük 2 haftalık talebi 2,212; q95 isabeti 17/17.
   - Tahmin dosyasında `order_up_to_95` / 2 hf medyan oranı: medyan 2.76, %10 = 1.77, %90 = 5.87, en yüksek 10.5 (48194).
     En yüksek oranlar toptan patlamalı ürünlerde görülüyor (48194'te 546 adetlik bir hafta var). 48194 için q95 447, geçmişte gözlenen değer 452.
   - Test dönemi q95/q50 ürün medyanı 2.61; geçmişteki ampirik oran 2.52.
   - Sonuç: güvenlik stokları talebin ağır sağ kuyruğunu yansıtıyor. Havuzlama ise düşük CV'li ürünlerde aralığı biraz fazla genişletiyor (bkz. O4).
6. **Monte Carlo (MC).**
   - Aynı tohumla tekrar üretilebilir ✓. Ters CDF düğümlerde doğru: q10 / q50 / q90 = 100.6 / 499.3 / 1149.7 ✓.
   - Kuyruk kırpma ve bağımsızlık varsayımı riski düşük gösteriyor (bkz. O3).
7. **Arayüz.**
   - `order_qty = max(0, hedef − eldeki)` doğru (`logic.py:57`, `streamlit_app.py:391`). Eldeki stoka yoldaki siparişlerin dahil olduğu yardım metninde yazıyor.
   - Yükleme kontrolleri (eksik sütun, boş dosya, tekrar, bilinmeyen kod, sayı olmayan değer, negatif değer, `inf`) çalışıyor.
   - Kodlar büyük harfe çevriliyor; tahmin dosyasında küçük harfli kod yok.
8. **Analiz / sözlük (örneklem kontrolü).**
   - Tercil kesimleri (10,900 / 17,535; 0.099 / 0.175), 70/30 talep sınıfı dağılımı ve normallik tablosu `results/` ile tutarlı.
   - Analiz raporundaki "%95'te normal formül şans eseri uyumlu" ifadesi havuzlanmış h1 artıkları için doğru. Ancak testte nokta+normal politikasının
     döngü hizmet düzeyi 0.891 (yanlılık ve ürün başına σ yüzünden); bu not rapora eklenmeli.
