# Tur 3 EDA: gerçek veri, 50 ürün (İngiltere), 2009-12-01 → 2011-12-09

Betikler: `eda_a.py` … `eda_d.py`, `plots.py`. Hacim = adet. "Q3/Q4" eşit uzunlukta alınır: 1 Tem–8 Eyl ve 1 Eki–9 Ara (70 gün). Kalem = fatura satırı (iptal eşleşmeli, `r2_a2/lines.parquet`, 78 168 satır).

## a. Mağaza toplamı (grafik 01)
- Haftalık ortalama 17,1 bin (medyan 16,1 bin); en yüksek hafta 57,5 bin (Mart 2010, tek büyük sipariş). Eki–Ara 2011 haftalık 20–23 bin, Tem–Eyl 2011 yaklaşık 15–16 bin.
- **Q4/Q3: 2010 = 1,49; 2011 = 1,29** (açık gün başına 1,47 ve 1,22). Q4 2010 tepeleri 34–38 bin/hafta, Q4 2011 tepesi 23 bin: sezon yükselişi iki yılda da var ama 2011'de zayıf.
- **Yıllık büyüme negatif**: son 12 ay / önceki 12 ay = 0,80 (1,022 M → 0,821 M). Çeyrek bazında 0,84 / 0,84 / 0,85 / **0,71 (Q4)**. ISO hf 36–49 toplamı 345 bin (2010) → 260 bin (2011). Açık gün: 298 → 285.
- Kesim öncesi son 28 açık-gün ortalaması ile ufuk karşılaştırması (test): ufuk/geçmiş = 0,97 / 1,20 / 1,05; geçen yılın aynı oranı 1,37 / 1,11 / 0,90. Yani geçen yıl oranı yönü yalnız 2 katta doğru, büyüklüğü tutmuyor.

## b. Talebin bileşenleri (grafik 02)
- Kalem büyüklüğü: medyan 10, %90 = 36, %95 = 96, %99 = 240, maks 10 000. **İlk %1 kalem (≥240, 781 adet) hacmin %30,4'ü; ilk %5 (≥96) %51,7'si.** ≥200 adet: kalemlerin %1,4'ü, hacmin %34,3'ü; ≥1000: %0,16 / %14,0.
- Müşteri (4 361 kayıtlı; satırların %20'sinde ID yok): **ilk 10 müşteri hacmin %18,5'i, ilk 50 %39,5'i, ilk 100 %48,2'si.** Büyük kalemlerde (≥200, 192 müşteri) ilk 10 = %49,9, ilk 50 = %85,6. 2010'da ilk 10 payı %22,8, 2011'de %16,9 (yoğunluk azalıyor).
- Tekrar eden büyük müşteriler (ilk 20): sipariş aralığı medyanı 5–33 gün, **aralık CV medyanı 0,82** (Poisson = 1, düzenli < 0,5); 20 müşteriden yalnız 1'i < 0,5 (7 siparişli). İlk 50 müşterinin 44'ü Eyl 2011 sonrası aktif; yani müşteri tabanı canlı ama sipariş zamanı rastgele.
- **Haftalık hacmin iki parçası:** küçük kalemler (<200): hacmin %66'sı, haftalık CV 0,30; büyük kalemler (≥200): %34, CV 0,96, haftalık toplamla korelasyon 0,90. Q4/Q3 küçük kalemlerde **1,31 (2010) ve 1,30 (2011)** (aynı!), büyük kalemlerde 1,85 → 1,27 (kararsız). Haftalık dalgalanmanın büyük kısmı toptan siparişlerden geliyor.

## c. Ürün düzeyi (grafik 03)
- Ürün Q4/Q3 oranı: 2010 medyan 1,29, 2011 medyan 1,04; iki yıl arası Spearman 0,49. 2011'de 19 ürün > 1,2, 22 ürün < 0,9, 9 ürün arada. Aylık profil korelasyonu (2010 vs 2011) medyan 0,41; 22/50 ürün > 0,5.
- **Güçlü sezonluk** (iki yılda da Q4/Q3 > 1,5): 9 ürün (21181, 21790, 21915, 21982, 22086, 22197, 22952, 84077, 84946); > 1,25: 15 ürün. 22086: Q3→Q4 ×28 (2010) ve ×15 (2011).
- **Q4−Q3 2011 artışı (+43,5 bin) tamamen 5 üründen**: 22197 (+15,0 bin), 22086 (+12,0), 84077 (+8,1), 22952 (+6,0), 21915 (+4,3) = +45,5 bin; diğer 45 ürün net −2 bin.
- Yaşam döngüsü: son satışı 15 Kas 2011 öncesi olan ürün yok (hepsi canlı); 6 ürün 2010'da ilk kez satıldı (22952: ilk satış 2010-09-17, Q4 2010'da 11,4 bin). Ürün YoY: Q3 medyan 0,77, Q4 medyan 0,67; 12 aylık oran medyan 0,82 (7 ürün < 0,5, 9 ürün > 1,2). İlk 5 ürün hacmin %23,5'i, ilk 10 %38,1'i. Açık günlerde ürün-gün sıfır oranı %24 (test dönemi %16).

## d. Diğer ülkeler (grafik 04)
- Aynı 50 ürün: hacmin %11,4'ü (240 bin / 2,10 M; 39 ülke; EIRE 61 bin, Hollanda 49 bin, Fransa 25 bin). Büyük tek kalem ≤ 1440.
- İngiltere ile haftalık korelasyon **0,14** (fark: 0,11); 2 hafta öncül 0,19; 28 günlük blok 0,30 (öncül 1 blok 0,38, ~26 gözlem). Q4/Q3 diğer ülkeler 1,23 (2010) / 0,92 (2011), İngiltere ham 1,66 / 1,29. **Öncü gösterge değil.**

## e. Mevcut tahminlerin hatası (grafik 05, `results/predictions.parquet`)
- Bias: ensemble 0,47 (katlar 0,48/0,47/0,46); ensemble_total 0,72 (0,79/0,69/0,70). WEEK_STORE_WAPE: **ensemble 53,1; ensemble_total 30,9**. Haftalık mağaza toplamı gerçek 10–23 bin; ensemble 7,4–10,0 bin; total 11,9–15,1 bin. Her kat ve her hafta düşük tahmin (Q4 haftaları 21–23 bin iken tahmin 13–15 bin).
- Ürün: ensemble'da 50/50 ürün düşük, 44/50 ürün Bias < 0,8; açığın (120 bin) %39'u ilk 5 üründe, %57'si ilk 10'da (22197 Bias 0,32; 22086 0,31; 84077 0,41; 21915 0,26; 85099B 0,58). ensemble_total'da açık 62 bin, ilk 5 ürün %54, 6 ürün aşırı tahmin (> 1,2).
- **Ölçek duyarlılığı:** ensemble ×2,0 → Bias 0,94 ama **MAE 42,1 → 47,3**; ensemble_total ×1,4 → Bias 1,01, MAE 49,4; düz ma_28 → Bias 0,92, MAE 53,8. Test açık ürün-gün ortalaması 62,7, medyanı 24: günlük MAE'yi enküçükleyen tahmin medyana yakındır, dolayısıyla **Bias ≥ 0,9 ile MAE ≤ 44 salt ölçekle birlikte sağlanamaz; gerçek beceri gerekir.**
- Test döneminde ≥200 adetlik kalemler hacmin %30,4'ü (≥1000: %12,2): modelin göremediği kısım.
- Haftalık gürültü tabanı: komşu 4 haftanın ortalamasıyla (oracle yumuşatma) mağaza haftalık WAPE'si 29,3 (test dönemi 21,7): **WEEK_STORE_WAPE ≤ 15 gerçekçi olmayabilir** (ma28 dev: 21,3).

## f. Sonuç
**Tahmin edilebilir:** (1) mağaza düzeyinde küçük kalem seviyesi (haftalık CV 0,30) ve sezon çarpanı (Q4/Q3 ≈ 1,30 iki yıl aynı); (2) açık/kapalı takvim ve hafta günü; (3) 9–15 güçlü sezonluk ürünün Q4 sıçraması; (4) genel seviye düşüşü (YoY ≈ 0,80).
**Edilemeyen:** (1) toptan siparişin zamanı/büyüklüğü (aralık CV 0,82; Q4 toptan çarpanı 1,85 → 1,27); (2) yeni ürün (22952) ve ürün bazlı Q4 oranı (ρ = 0,49); (3) diğer ülke verisinden öncü sinyal; (4) tek haftalık mağaza toplamı (gürültü tabanı ~22–29%).

**Deney ajanları için öneriler**
1. Yukarıdan aşağı (hiyerarşik): mağaza (veya küçük kalem) haftalık seviyesini × sezon indeksiyle tahmin et, ürün paylarına son 28–91 günle dağıt. WEEK_STORE hedefi için tek yol; ma28 zaten 21,3.
2. Talebi böl: baz (<200 veya ürün p95) ve toptan (≥200). Baza ortalama-odaklı kayıp (Poisson/Tweedie, kırpmasız ya da %99,9); toptan için geçmiş toptan hacminin büzülmüş beklenen değeri; ayrı raporla.
3. Sezon: haftalık mağaza sezon indeksi (1 Eki rampası, Q4/Q3 ≈ 1,30), güçlü sezonluk ürünlerde ürüne özel büyütme (yoksa mağaza oranına büz). Ham t−364 kullanma (ly: Bias 1,22 yaz); gerekirse YoY ≈ 0,80 ile düzelt.
4. Bias'ın ana kaynağı medyan harmanı (ağırlık 0,4) + %99 hedef kırpma + sıfır yığılması; ortalama tabanlı seviyeyle yeniden dene, Bias için kat bazlı kalibrasyon (son k kesimin gerçek/tahmin oranı) dev katlarında doğrula.
5. Hedefleri ayır: günlük MAE ≤ 44 ile Bias ≥ 0,9 aynı çıktıyla çelişiyor; günlük çıktı (medyan/MAE) ve toplam çıktı (ortalama/WAPE_28g, WEEK_STORE) ayrı tasarlansın. Orkestratör için: WEEK_STORE ≤ 15 gürültü tabanının altında, ≤ 22–25 daha gerçekçi.
6. Diğer ülke ve müşteri-zamanlama özniteliklerine zaman harcama (r = 0,14; aralık CV 0,82).
7. Dev Q4 2010 katları 2010 ölçeğinde (YoY 0,80): mutlak MAE'yi test ölçeğiyle kıyaslama; referansa göreli ve `q4_*`/`summer_*` sütunlarıyla karar ver; seçim yalnız dev, test yalnız orkestratör kararıyla.
8. Q4 2010 katlarında lag-364 NaN: yoy özniteliklerinin Q4 etkisini eğitimde görebilmesi için 2010 Q4'ü eğitimde tut, ancak yaz katlarında (2011) yoy dolu; iki küme ayrı raporlanmalı.
