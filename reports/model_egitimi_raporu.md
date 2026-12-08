# Model Eğitimi ve Gerçek Veri Değerlendirme Raporu

> **Veri:** UCI Online Retail II — 1.067.371 fatura satırı, 2009-12-01 → 2011-12-09
> **Kapsam:** Birleşik Krallık, toplam adede göre en çok satan 50 ürün, günlük talep (36.950 ürün-gün)
> **Test:** 3 kat × 28 gün (kesim tarihleri 2011-09-16, 2011-10-14, 2011-11-11), genişleyen pencere
> **Seçim kuralı:** Tur 1-2'de her seçim yalnızca 3 *doğrulama* katında yapıldı (2011-06-24, 07-22, 08-19); Tur 3'te seçimler 6 *dev* katında yapıldı (3× Q4 2010: kesim 2010-09-17, 10-15, 11-12; 3× yaz 2011: 2011-06-24, 07-22, 08-19); test katları en sonda, seçilen yöntem için bir kez ölçüldü
> **Yeniden üretim:** `make data run-full` (tablolar) ve `python reports/make_figures.py` (şekiller)

**Okuma kılavuzu (terimler).**
- **MAE** (ortalama mutlak hata): günlük tahminin gerçekten ortalama kaç adet saptığı. Düşük iyidir.
- **WAPE**: toplam mutlak hatanın toplam talebe oranı (%). Düşük iyidir; %100'ün üstü, hatanın talebin kendisinden büyük olduğu anlamına gelir.
- **Bias** (yanlılık): toplam tahmin / toplam gerçek. 1 = toplamı tutturuyor; 0,47 = talebin yalnızca %47'sini tahmin ediyor (düşük tahmin).
- **WAPE_28g**: her ürün için 28 günlük *toplam* talep tahmininin hatası (%). Stok politikası tedarik süresindeki toplam talebi kullandığı için stok kararına en yakın ölçüttür.
- **WEEK_STORE_WAPE** (mağaza toplamı haftalık WAPE): 50 ürünün toplamı, kesimden sonraki 7 günlük 4 blok için Σ|gerçek−tahmin| / Σgerçek × 100; kat başına hesaplanıp ortalanır. "Mağazanın haftalık toplam satışını tutturuyor mu" sorusunu ölçer; ürün ayrımına bakmaz.
- **Baz talep / toptan**: fatura kalemi 200 adetten küçükse "baz", 200 ve üstüyse "toptan" sipariş sayılır. **Poisson kaybı**: sayım verisi için ortalamayı hedefleyen (yansız toplam veren) hata ölçütü.
- **Doğrulama / test katı**: modelin eğitimde görmediği 28 günlük dönemler. Doğrulama seçim için, test yalnızca son not vermek için kullanılır.
- **LOFO** (bir katı dışarıda bırak): 3 katın 2'sinde seçim yapıp seçimi dışarıda kalan 3. katta ölçmek; aşırı uyumu (seçimin şansa uymasını) tahmin etmenin dürüst yolu.
- **Tweedie kaybı**: sıfırların çok olduğu, zaman zaman büyük sıçramalar içeren talep için uygun bir hata ölçütü. **Tohum**: modelin rastgelelik başlangıç sayısı; 5 tohumun ortalaması sonucu kararlılaştırır.
- **erratic / lumpy**: düzensiz talep sınıfları (Syntetos–Boylan); bu veride 50 ürünün 29'u erratic, 21'i lumpy, hiçbiri "smooth" değil.

---

## 1. Özet

Önceki final model (LightGBM, test MAE 42,675, WAPE %79,7) iki turda iyileştirildi ve **iki çıktı** elde edildi; üçüncü tur (aşağıdaki "Tur 3" bölümü) bunlara stok önerisi için kullanılan **üçüncü çıktıyı (`stock`)** ekledi:

1. **`ensemble` — günlük çıktı** (günlük grafik ve günlük MAE için): 5 tohumlu LightGBM (Tweedie gücü 1,9; 180 gün yarı ömürlü zaman ağırlığı; EWM ve geçen yıl öznitelikleri) × 0,6 + son 28 açık günün medyanı × 0,4. Test MAE 42,06 (önceki finale göre −%1,4).
2. **`ensemble_total` — toplam çıktı** (sipariş ve güvenlik stoku için): Poisson modeli, MA-28 ve doğrudan 28 günlük toplam modelinin ortalaması × 0,95; toplam, `ensemble`'ın günlük şekline dağıtılır. Test WAPE_28g %39,4 (`ensemble` %54,2, MA-28 %43,2). Bedel: günlük MAE 44,14.

Kritik bulgu: MAE'yi en aza indiren tüm modeller **toplam talebi düşük tahmin ediyor** (`ensemble` Bias 0,47). Büyük toptan siparişler öngörülemediği için MAE medyana yakın tahmini ödüllendiriyor; stok kararı ise toplam talebe bağlı. Bu yüzden WAPE_28g ölçütü eklendi ve iki çıktı ayrıldı.

**Test sonuçları** (`results/model_comparison.csv`, 3 test katı × 28 gün, 50 ürün; Tur 3 sütunu ve modelleri dahil):

| Model | MAE (adet/gün) | WAPE (%) | Bias | WAPE_28g (%) | WEEK_STORE_WAPE (%) |
|---|---:|---:|---:|---:|---:|
| **ensemble** (günlük final) | **42,06** | **78,5** | 0,47 | 54,2 | 53,0 |
| MM-28 (son 28 açık gün medyanı) | 42,57 | 79,5 | 0,47 | 55,5 | 53,3 |
| LightGBM (yeni ayar, tek tohum) | 42,75 | 79,7 | 0,46 | 54,9 | 53,8 |
| XGBoost | 43,38 | 81,0 | 0,61 | 44,5 | 40,8 |
| **ensemble_total** (önceki toplam çıktı) | 44,14 | 82,5 | 0,73 | **39,4** | 30,9 |
| MA-28 açık gün (`ma_28_open`, kapalı gün 0) | 49,29 | 92,3 | 0,93 | 43,6 | 18,9 |
| **stock** (Tur 3 stok çıktısı, son hâl: Noel düzeltmesi dahil, bkz. not (e)) | 49,44 | 92,6 | **0,98** | 40,9 | 19,5 |
| Random Forest | 49,50 | 92,6 | 0,98 | 39,9 | **16,5** |
| MA-28 (kapalı günleri sıfırlamaz) | 53,82 | 100,6 | 0,93 | 43,2 | 18,2 |
| MA-7 | 57,02 | 107,6 | 0,97 | 61,8 | 30,2 |
| Persistence | 58,26 | 109,3 | 0,87 | 74,0 | 23,8 |
| Mevsimsel Naive (7) | 60,01 | 113,6 | 0,97 | 61,8 | 30,2 |
| *Önceki final: LightGBM (önceki commit)* | *42,675* | *79,7* | — | — | — |

Önceki final satırı önceki commit'teki `results/model_comparison.csv` dosyasından alınmıştır; Bias, WAPE_28g ve WEEK_STORE_WAPE o sürümde hesaplanmıyordu. Yeni tablodaki "LightGBM" satırı (42,75) aynı model ailesinin yeni yapılandırmayla tek tohumlu halidir.

![Test günlük MAE karşılaştırması](figures/model_comparison_online_retail.png)

![Test WAPE_28g karşılaştırması](figures/toplam_hata_karsilastirma.png)

**Proje başarı ölçütü** (en iyi basit yöntem MA-28'e göre günlük MAE'de en az %10 iyileşme): **sağlandı.** Eşik 53,82 × 0,90 = 48,44. `ensemble` 42,06 ile MA-28'e göre **%21,9** iyi (53,82 → 42,06); `ensemble_total` 44,14 ile %18,0 iyi. Önceki final %20,7 idi.

**Tezde açıkça yazılması gereken üç dürüst not:**
- Basit **MM-28** (son 28 açık günün medyanı) günlük MAE'de LightGBM'e çok yakın (42,57 ve 42,75); karmaşık modelin günlük MAE'ye katkısı küçük, kazanç büyük ölçüde "medyan gibi tahmin etmekten" geliyor. Bu veride (toptan, çok düzensiz talep) bu şaşırtıcı değil.
- Önceki finale göre iyileşme küçük (%1,4) ve 3. test katında (Noel dönemi) yok.
- Tur 1-2'de hiçbir model Bias'ı 1'e çıkaramadı (`ensemble_total` talebin yalnızca ~%73'ünü tahmin ediyordu); Tur 3'ün `stock` çıktısı bunu çözdü (son hâl Bias 0,98; tek seferlik ölçümde 0,99), ama WAPE_28g'de (son hâl 40,9; tek seferlik 41,4) `ensemble_total`'dan (39,4) ve Random Forest'tan (39,9) geride (ayrıntı: Tur 3 bölümü).

---

## Tur 3 — Gerçek seviyeye yaklaşma

**Soru.** Önceki stok çıktısı (`ensemble_total`) toplam talebi hâlâ %27 düşük tahmin ediyordu (Bias 0,73); günlük çıktı (`ensemble`) %53 düşük (Bias 0,47). Stok kararı toplam talebe bağlı olduğundan asıl şikâyet "tahmin gerçek seviyenin altında kalıyor" idi. Tur 3 bu soruna odaklandı. Tur 3'ün seçimleri (L2 hattı, λ, harman ağırlıkları) 6 *dev* katında verildi (3 kat Q4 2010: kesim 2010-09-17, 10-15, 11-12; 3 kat yaz 2011: 2011-06-24, 07-22, 08-19); test katları (2011-09-16, 10-14, 11-11) yalnızca seçilen tek aday için **bir kez** çalıştırıldı. Tatil faktörü bu tek seferlik ölçümden sonra eklendi (bkz. "Yöntem dürüstlüğü notu"). Deney çıktıları `experiments/r3/` altındadır.

### Hedefler ve neden revize edildi

| Ölçüt | Hedef | Gerekçe |
|---|---|---|
| Bias (Σtahmin / Σgerçek) | 0,90 – 1,10 | Düşük tahmin şikâyetinin doğrudan karşılığı |
| WEEK_STORE_WAPE | ≤ 22 (ilk taslakta ≤ 15) | EDA: haftalık mağaza toplamının kendi gürültü tabanı %22-29 (aşağıda); ≤ 15 gerçekçi değil |
| WAPE_28g (ürün başına 28 günlük toplam) | ≤ 30 | Korundu, ama bu veride ulaşılamaz bulundu (aşağıda) |
| Günlük MAE ≤ 44 | **bu çıktı için bırakıldı** | MAE ≤ 44 ile Bias ≥ 0,9 aynı çıktıyla çelişiyor: ensemble ×2 → Bias 0,94 ama MAE 42,1 → 47,3 (EDA). Günlük MAE hedefi günlük çıktının (`ensemble`, test 42,06) işidir |

İki sayısal gerekçe: (1) komşu 4 haftanın ortalamasıyla bile (kâhin yumuşatma) mağaza haftalık WAPE'si 29,3 (test döneminde 21,7); (2) baz talep **kusursuz** bilinse bile toptan tahmini WAPE_28g'yi ancak **29,1**'e indirir (dev, L2 bileşen teşhisi); gerçek baz tahminiyle (baz hatası 29,9) 38,4 olur. Yani WAPE_28g ≤ 30 modelden değil, verinin yapısından (toptan siparişlerin zamanı ve büyüklüğü) gelen bir tabandır.

### EDA bulguları (`experiments/r3/eda/EDA.md`)
- **Talep iki parçalı.** Fatura kalemlerinin medyanı 10 adet, %99'u 240 adet ve altında; ≥ 200 adetlik kalemler kalemlerin %1,4'ü ama hacmin **%34,3'ü**. Küçük kalemler (< 200) hacmin %66'sı ve haftalık CV'si 0,30; büyük kalemlerin haftalık CV'si 0,96 ve haftalık toplamla korelasyonu 0,90: **haftalık dalgalanmanın büyük kısmı toptan siparişlerden geliyor.**
- **Toptan zamanı rastgele.** Tekrar eden büyük müşterilerde sipariş aralığının CV medyanı 0,82 (Poisson = 1; düzenli < 0,5). İlk 10 müşteri hacmin %18,5'i, büyük kalemlerde %49,9'u.
- **Sezon var ama zayıflıyor.** Q4/Q3 oranı 2010'da 1,49, 2011'de 1,29; küçük kalemlerde iki yılda da ≈ 1,30 (1,31 ve 1,30). Yıllık büyüme negatif: son 12 ay / önceki 12 ay = 0,80 (Q4 için 0,71). Q4 − Q3 2011 artışı (+43,5 bin) tamamen 5 üründen geliyor.
- **Mevcut çıktılar her kat ve her hafta düşük tahmin ediyordu:** Bias `ensemble` 0,47, `ensemble_total` 0,72; haftalık mağaza toplamı gerçek 10-23 bin iken `ensemble` 7,4-10,0 bin.
- **Bias'ın ana nedeni modelin kendisi:** ağır, düzenlenmemiş LightGBM (127 yaprak, `min_child_samples` 10, 1000 ağaç) baz hedefinde bile Bias 0,70-0,77 verdi (eğitimde 1,0; yani aşırı uyum). Düzenlileştirme (15 yaprak, `min_child_samples` 100) baz Bias'ını 0,70 → 0,87-0,95'e çıkardı.
- **Diğer ülkeler öncü gösterge değil** (İngiltere ile haftalık korelasyon 0,14); müşteri-zamanlama özniteliklerine zaman harcanmadı.

### Üç hat, birleştirme ve hibrit turu (yalnızca dev, 6 kat)
Üç bağımsız hat denendi (L1: yukarıdan-aşağı sezonsal mağaza toplamı + ürünlere pay; L2: baz talep + toptan ayrıştırması; L3: aşağıdan-yukarı Poisson LightGBM, 150 ürün ×5 ağırlık, blok bootstrap). Kaynaklar: `experiments/r3/{l1,l2,l3}/SONUC.md`, `experiments/r3/baseline_dev.csv`.

| Dev (6 kat) | Bias | WAPE_28g | WEEK_STORE | MAE | Bias q4 / yaz |
|---|---:|---:|---:|---:|---:|
| ensemble (günlük, ref.) | 0,409 | 59,8 | 59,1 | 49,15 | 0,41 / 0,41 |
| ensemble_total (ref.) | 0,678 | 41,0 | 33,6 | 52,18 | 0,66 / 0,70 |
| MA-28 açık gün (ref.) | 0,939 | 43,2 | 21,3 | 59,90 | 0,90 / 0,98 |
| geçen yıl aynı gün (ref.) | 1,063 | 52,8 | 34,0 | 70,62 | 0,91 / 1,22 |
| L1 yukarıdan-aşağı | 0,928 | 42,9 | 21,9 | 56,71 | 0,82 / 1,04 |
| **L2 baz + toptan (λ = 1,25)** | **0,971** | **38,4** | **19,5** | 59,30 | **0,91 / 1,03** |
| L3 aşağıdan-yukarı | 0,834 | 39,4 | 22,9 | 56,02 | 0,80 / 0,87 |

L2, Bias'ı hem Q4 hem yaz katlarında 0,90-1,10 bandına sokan tek hattır. **Birleştirme** (L1/L2/L3 ağırlıklı harman, `experiments/r3/combo`): bandı koruyan en iyi harman (L2 %90 + L3 %10) WAPE_28g'yi yalnızca 0,45 puan (38,38 → 37,93) iyileştirdi; bir kat dışarıda (LOFO) değerlendirildiğinde harman L2'den **kötü** çıktı (WAPE_28g 38,8-39,5 ve WEEK 20,6-20,9; L2 tek başına 38,4 ve 19,5). **Hibrit** (L2 seviyesi, ürün dağılımı `ensemble_total`'dan; `experiments/r3/hybrid`): en iyi varyant yalnızca 0,22 puan kazandırdı ve ürün payını `ensemble_total`'dan almak WAPE_28g'yi kötüleştirdi (41,4 / 38,4). Sonuç: ek karmaşıklık getirmeyen **L2 tek başına** seçildi (λ = 1,25 şart: λ = 1,0-1,1'de Q4 Bias'ı 0,84-0,87'de kalıyor).

### Seçilen model: `stock` (kod: `src/models/stock.py`)
- **Baz talep** (kalem < 200 adet): Poisson kayıplı, düzenlileştirilmiş (15 yaprak, `min_child_samples` 100, 600 ağaç, `reg_lambda` 10), kırpmasız LightGBM; 3 tohum, 90 gün yarı ömürlü zaman ağırlığı, mağaza sezon öznitelikleri (geçen yıl mağaza sezon indeksi, YoY, ürünün mağaza payı). Sonra %50 LightGBM + %50 son 28 açık günün baz ortalaması; kapalı günlerde 0.
- **Toptan** (kalem ≥ 200): ürün başına son 60 açık günün toptan hacmi / 60, mağaza ortalamasına %30 büzülmüş, × `is_open`.
- **Toplam = baz + 1,25 × toptan.** Parametreler `configs/config.yaml` `stock:` bölümünde.
- Kalem düzeyi veri `data/processed/lines.parquet` (78.168 kalem, iptaller düşülmüş). `src/data/clean.py::build_lines` günlük tabloyla **aynı** temizlemeyi kullanır; (ürün, gün) kalem toplamı günlük `qty` ile birebir eşittir (test: `test_lines_match_daily`; gerçek veride de `experiments/r2_a2/lines.parquet` ile satır satır aynı).
- **Sızıntı güvenceleri:** kesim sonrası `qty`/`price` maskelenir, kesim sonrası kalemler okunmaz (assert), toptan eşiği sabit ve yalnızca kesim öncesi kalemlerle uygulanır, sezon öznitelikleri en fazla t − 28 (geçen yıl için t − 350) veriyi görür. Test: kesim sonrası `qty` ve kalemler bozulunca çıktı birebir aynı kalıyor, kesim öncesi bozulunca değişiyor (`test_stock_no_leakage`).

### Test kilit noktası (bir kez; `experiments/r3/combo/test_once.json`)
Kesimler 2011-09-16, 10-14, 11-11. Stock için iki ayrı ölçüm vardır: (i) **tek seferlik test ölçümü** (tatil faktörü öncesi, `experiments/r3/combo/test_once.json`; deney kodu ile ürün-gün düzeyinde fark 0, 2011-09-16 kesimi için doğrulandı) ve (ii) **son hâl** (tatil faktörü dahil, `results/model_comparison.csv`, `python -m src.pipeline` ile üretildi). Son hâl, Özet ve hedef tablosunda kullanılan değerdir. Diğer modellerin satırları iki ölçümde de aynıdır; yalnızca `stock` tatil faktörüyle değişmiştir.

| Test | Bias | WEEK_STORE_WAPE | WAPE_28g | MAE | Kat MAE (1 / 2 / 3) | Kat Bias (1 / 2 / 3) |
|---|---:|---:|---:|---:|---|---|
| **stock, son hâl** (L2, λ = 1,25, tatil faktörü dahil) | **0,982** | **19,5** | **40,9** | **49,44** | — | — |
| stock, tek seferlik (tatil faktörü öncesi) | 0,993 | 19,6 | 41,4 | 49,72 | 46,39 / 53,56 / 49,23 | 1,13 / 0,87 / 0,98 |
| ensemble_total (önceki stok çıktısı) | 0,727 | 30,9 | 39,4 | 44,14 | 39,77 / 48,56 / 44,08 | 0,79 / 0,69 / 0,70 |
| ensemble (günlük çıktı) | 0,470 | 53,0 | 54,2 | 42,06 | 37,11 / 46,11 / 42,95 | 0,48 / 0,47 / 0,46 |
| MA-28 açık gün | 0,931 | 18,9 | 43,6 | 49,29 | 45,94 / 53,69 / 48,23 | 1,02 / 0,88 / 0,89 |

![Haftalık toplam talep: gerçek, stock, ensemble_total, ensemble](figures/toplam_talep_yanlilik.png)

**Asıl şikâyetin cevabı:** 84 test gününün toplamında `stock` gerçek talebin **%98'ini** tahmin ediyor (`ensemble_total` %72, `ensemble` %47); toplam seviye gerçeğe yaklaştı. Ama şekil de gösteriyor ki `stock` haftalık dalgalanmayı (ör. 9 Ekim ve 6-20 Kasım haftalarındaki toptan sıçramalarını) izleyemiyor, yalnızca seviyeyi tutturuyor; bu, toptan zamanının tahmin edilemezliğinin beklenen sonucudur.

### Hedef durumu (test)

| Ölçüt | Hedef | `stock` (son hâl) | `ensemble_total` | `ensemble` |
|---|---|---|---|---|
| Bias | 0,90 – 1,10 | 0,98 ✔ | 0,73 ✘ | 0,47 ✘ |
| WEEK_STORE_WAPE | ≤ 22 | 19,5 ✔ | 30,9 ✘ | 53,0 ✘ |
| WAPE_28g | ≤ 30 | 40,9 ✘ | 39,4 ✘ | 54,2 ✘ |

Not: `stock` hücreleri son hâldir (tatil faktörü dahil). Tek seferlik ölçümde (`test_once.json`) değerler Bias 0,99, WEEK 19,6, WAPE_28g 41,4'tü; hedef sonuçları değişmez.

![Modeller ve üç hedef ölçüt](figures/hedef_karsilastirma.png)

### Dürüstlük notları (tezde açıkça yazılmalı)
- **(a) Kazanç esasen "düşük tahmini düzeltmekten" geliyor.** Kapalı günleri bilen basit MA-28 (`ma_28_open`) mağaza toplamında `stock`'a çok yakın: test Bias 0,93 ve WEEK_STORE_WAPE 18,9 (`stock` son hâl: 0,98 ve 19,5; yani WEEK'te MA-28 daha iyi). Dev'de de benzer (MA-28 Bias 0,94, WEEK 21,3; `stock` 0,97 ve 19,5). `ensemble_total` ile `ensemble` bu tabloda kötü görünüyor çünkü MAE için ayarlıydılar ve seviyeyi düşük tutuyorlardı; karmaşık ayrıştırmanın MA-28'e göre ek getirisi Bias'ta +0,05, WEEK'te ise yok.
- **(b) Ürün düzeyinde `stock` testte `ensemble_total`'dan kötü.** WAPE_28g test: 40,9 (`stock`, son hâl) / 39,4 (`ensemble_total`); dev'de tersi: 38,4 / 41,0. Rejim farkı olası neden (dev'in yarısı Q4 2010 ve yaz, test Q4 2011); dev'den çıkarılamaz. Ek olarak Random Forest (ilk turdan kalma, dev'de bu hatlarla karşılaştırılmadı) testte WEEK_STORE_WAPE'de (16,5 / 19,5) ve WAPE_28g'de (39,9 / 40,9) `stock`'tan daha iyi; Bias'ta neredeyse eşit (0,979 / 0,982) ve MAE'de `stock` çok az önde (49,44 / 49,50). Yani `stock`'un testte açık ara en iyi olduğu bir ölçüt yoktur; MAE'de fark gürültü düzeyindedir. Haftalık hedefi (≤ 22) ve Bias bandını MA-28 açık gün (`ma_28_open`: Bias 0,93, WEEK 18,9) da sağlıyor. Seçim yalnızca dev'e dayandığı ve test yalnızca bir kez bakıldığı için model değiştirilmedi.
- **(c) λ = 1,25 Q4 2010 katlarına göre seçildi; aşırı tahmin riski var.** λ, dev'de Q4 Bias'ını ≥ 0,90 yapan en küçük değere yakın seçildi (λ = 1,2'de Q4 0,896). Q4 2010'un güçlü sıçraması Q4 2011'de zayıf (YoY 0,80). Tek seferlik ölçümde kat Bias'ları 1,13 / 0,87 / 0,98 (ortalama 0,99): tek kesimde ±%13 sapma var; Bias bandı ortalamada tutuyor, her kesimde garanti değil. Gelecek pencere için aşağıdaki uyarıya bakın.
- **(d) Q4 2010 katlarında geçen yıl verisi yok.** Veri 2009-12-01'de başladığı için kesimler 2010-09-17 ... 11-12 için geçen yıl (sezon) öznitelikleri boş; ilk katta (kesim 2010-09-17) Bias yalnızca 0,74, yani 0,90 için gereken ~%40'lık Q4 artışı hiçbir geçmişten öğrenilemiyor. Q4 dev Bias'ının 0,91 olması bu katın diğer ikisince telafi edilmesine ve λ'ya dayanır.
- **(e) Gelecek pencere (2011-12-10 → 2012-01-06) uyarısı ve Noel düzeltmesi.** Düzeltmesiz `pred_stock` 28 günlük toplamı **48.988** idi (baz 29.673 + 1,25 × beklenen toptan 15.452); geçen yılın aynı penceresinin gerçek satışı 33.821 (365 gün kaydırma, 15 açık gün) → yaklaşık **1,45 kat**. Neden: model açık gün başına seviyeyi son 28-60 açık günden alıyor; Noel öncesi son haftalarda ve yılbaşı sonrası ilk günlerde açık gün başı satış belirgin düşüyor, dev ve test katları bu pencerenin yalnızca bir kısmını içerir: test 2011-11-11 katı 1-9 Aralık'ı, dev 2010-11-12 katı 1-10 Aralık'ı içerir; 24 Aralık–15 Ocak arası hiçbir katta yok.
  - *Ölçüm* (50 ürün toplamı, açık gün başı; `experiments/r3/holiday/profile.py`): pencere açık gün başı ortalaması / kesimden önceki son 28 açık gün ortalaması, kesim = 9 Aralık. **2010 Noel (kesim 2010-12-09): baz 0,58, toptan 0,30, toplam 0,47.** **2009 Noel:** veri 2009-12-01'de başladığı için kesim öncesi yalnızca 9 açık gün var (28 gün yok); oran bu 9 günle hesaplandı: baz 0,68, toptan 0,33, toplam 0,52 (zayıf referans; tek bir toptan sıçraması 3 Aralık'ta 12.576 adet). Hafta profili (açık gün başı baz): 2010 → 6-12 Ara 2.466, 13-19 Ara 1.945, 20-23 Ara 762, 4-9 Oca 1.955 (kesim öncesi 28 açık gün: 2.958); toptan 704 → 182 → 1.224 → 640. 24 Aralık - 3 Ocak mağaza kapalı.
  - *Düzeltme* (`stock.holiday`, `src/models/stock.py::holiday_factors`): 1 Aralık - 15 Ocak ay-gün penceresinde baz ve toptan ayrı ayrı, geçen yılın aynı ay-günü civarının (±3 gün) açık gün ortalaması / geçen yılın kesim öncesi son 28 (baz) ya da 60 (toptan) açık gün ortalaması ile çarpılır; yalnızca kesim öncesi veriden öğrenilir, yıllar ortalanır, [0,2; 1,5]'e kırpılır, veri yoksa 1; pencere dışında f = 1.
  - *Dışarıda tutulmuş sınama* (kesim 2010-12-09, tahmin 2010-12-10 → 2011-01-06, faktör yalnızca 2009-12/2010-01 verisinden; `experiments/r3/holiday/holdout.py`; gerçek Σ = 33.821):

    | | Σ tahmin | Bias | WAPE_28g | WEEK_STORE_WAPE | MAE |
    |---|---|---|---|---|---|
    | düzeltmesiz | 71.385 | 2,11 | 115,0 | 111,1 | 43,8 |
    | yalnız baz düzeltmeli | 59.602 | 1,76 | 83,4 | 76,2 | 37,6 |
    | yalnız toptan düzeltmeli | 48.230 | 1,43 | 57,2 | 43,6 | 31,6 |
    | **baz + toptan düzeltmeli (src'de)** | **36.447** | **1,08** | **42,7** | **33,0** | **26,4** |

    Sonuç: Bias 1'e yaklaştı ve iki hata ölçütü de belirgin iyileşti; ama hedeflerin (WAPE_28g ≤ 30, WEEK ≤ 15) hâlâ dışında. Yarım uygulama (shrink 0,5-0,75) daha kötü (Bias 1,59 / 1,33). half_width 1-7 ve alt sınır 0,1-0,3 için Bias 1,07-1,21, WAPE_28g 42-46 (sonuç parametreye duyarlı değil). **Sınırlar:** tek pencere, tek öğrenme yılı (2009'un referansı yalnızca 9 açık gün), düzeltmesiz model bu kesimde zaten aşırı yüksekti (Bias 2,11) — iyileşmenin bir kısmı "her şeyi aşağı çekme"den gelir; 2010'un faktörü 2011'de tutacağı garanti değil. Test katlarından 2011-11-11 kesimi pencerenin ilk 9 gününü (1-9 Aralık) içerdiğinden `stock` test satırı değişti: MAE 49,72 → 49,44, Bias 0,993 → 0,982, WAPE_28g 41,4 → 40,9, WEEK 19,6 → 19,5. Bu değişimin bir bedeli var: 1-9 Aralık'ta Σ tahmin 26.338 → 23.667 (gerçek 27.128), yani bu günlerin Bias'ı 0,97 → 0,87'ye kötüleşti; test toplamındaki iyileşme bu günlerde daha düşük tahmin etmekten geliyor. Dev ve diğer test katları aynı (pencere dışı veya önceki yıl verisi yok → f = 1).
  - *Yeni gelecek tahmin* (faktör 2009 ve 2010 verisinden): **`pred_stock` Σ = 24.744** (baz 18.134 + 1,25 × toptan 5.288 = 6.610), geçen yılın 33.821'inin **0,73 katı** (yalnız 2010 öğrenilirse 23.678). Yıllık büyüme ~0,80 ile yaklaşık 27.000 beklenir. Düzeltme tahmini gerçek seviyenin altına çekme eğiliminde: 1-9 Aralık'ta da düzeltilmiş tahmin gerçeğin altında kaldı (23.667 / 27.128, bkz. yukarıda), bu yüzden 24.744'ün düşük olması olasıdır. Gerçek 2011-12/2012-01 verisi yok; bu yalnızca makullük kontrolüdür. **Uyarı:** stok kararında Noel penceresi için geçen yılın gerçekleşmesini (33.821 × ~0,8 ≈ 27.000) ikinci referans olarak kullanın; düzeltmeli tahmin tek bir geçmiş Noel'e dayanır.

### Yöntem dürüstlüğü notu
- **(a) EDA test dönemini de gördü.** `experiments/r3/eda` test dönemi tahminlerini ve kalemlerini de inceledi. Haftalık hedefin 15'ten 22'ye gevşetilmesi ve baz/toptan ayrıştırma önerisi kısmen bu bilgiden etkilendi. Model parametreleri (λ, harman ağırlıkları vb.) yine yalnız dev katlarında seçildi.
- **(b) Tatil faktörü, tek seferlik test ölçümünden sonra eklendi.** 2011-11-11 test katı 1-9 Aralık günlerini etkiliyor: o günlerde Σ tahmin 26.338 → 23.667 (gerçek 27.128), yani bu günlerin Bias'ı 0,97 → 0,87. Faktör tek gerçek dış-örnek Aralık kanıtında seviyeyi gerçeğin altına çekti; MAE yalnızca daha düşük tahmin nedeniyle iyileşti. Faktör buna bakılarak değiştirilmedi.
- **(c) 2010 Noel sınaması tam holdout değil.** "Dışarıda tutulmuş" sınama (kesim 2010-12-09) tam dışarıda değil: `experiments/r3/holiday/profile.py` aynı pencerenin oranlarını önceden inceledi, `sens.py` parametreleri aynı pencerede taradı. Bu bir doğrulamadır, saf holdout değil.
- **(d) Seçilim yanlılığı.** Top-50 ürün seçimi tüm dönem toplamıyla yapılıyor ve backtest'te `is_open` gerçekleşen takvimden geliyor; ikisi de tüm modelleri biraz iyimser gösterir.

### Üç çıktı ne için kullanılır

| Çıktı | Sütun (`results/forecast_next_28d.csv`) | Kullanım |
|---|---|---|
| `ensemble` | `pred` | Günlük grafik ve günlük MAE raporu (günlük hatayı en aza indirir, toplamı düşük tahmin eder) |
| `ensemble_total` | `pred_total` | Önceki stok çıktısı; yalnızca karşılaştırma için tutulur |
| `stock` | `pred_stock` | **Stok önerisi** (`src/inventory/policy.py` ve Streamlit ekranı: `pred_stock`, yoksa `pred_total`, o da yoksa `pred`) |

Kalem tablosu olmayan veride (ör. kenar çubuğundan yüklenen CSV) `stock` hesaplanamaz; backtest `stock` satırını `ensemble_total` ile aynı yazar, uygulama `pred_total`'a düşer.

### Bu turda eklenen ölçüt ve taban
`results/model_comparison.csv` artık MAE, RMSE, MAPE, WAPE, Bias, WAPE_28g ve WEEK_STORE_WAPE sütunlarını içerir; yeni taban model `ma_28_open` (son 28 açık günün ortalaması × `is_open`) eklendi, mevcut `ma_28`'e dokunulmadı. Doğrulama: `python -m pytest -q` 33 test geçiyor, `ruff check src app tests reports` temiz; `ensemble` satırı değişmedi (MAE 42,058).

---

## 2. Yöntem

### 2.1 İş bölümü
Çalışma iki turda, birbirinden bağımsız ajanlarla (her biri ayrı klasörde, `experiments/` altında) yürütüldü ve sonuçlar `experiments/integrate/` ile birleştirildi.

| Tur | Ajan | Görev | Klasör |
|---|---|---|---|
| 1 | A | Öznitelik mühendisliği | `experiments/agent_a` |
| 1 | B | Kayıp fonksiyonu ve hiperparametre ayarı | `experiments/agent_b` |
| 1 | C | Topluluk (ensemble) ve son işlem | `experiments/agent_c` |
| 2 | R2-A1 | Ufuk kovalı doğrudan tahmin | `experiments/r2_a1` |
| 2 | R2-A2 | Fatura kalemi sinyalleri, "baz talep + toptan sipariş" ayrıştırması | `experiments/r2_a2` |
| 2 | R2-A3 | 150–500 ürünle global model | `experiments/r2_a3` |
| 2 | R2-A4 | Düşük tahmin yanlılığı ve 28 günlük toplam talep | `experiments/r2_a4` |

### 2.2 Doğrulama ve test kuralı
- Tur 1-2'deki tüm deneyler ve seçimler yalnızca 3 **doğrulama** katında (kesimler 2011-06-24, 07-22, 08-19) yapıldı; Tur 3'ün 6 dev katı için bkz. Tur 3 bölümü. Test katları (2011-09-16, 10-14, 11-11) her ajanda yalnızca seçilen tek yöntem için en sonda bir kez çalıştırıldı; test sonucuna bakıp geri dönülmedi.
- Her yeni öznitelik için **sızıntı kontrolü** yapıldı: öznitelikler iki kez (tüm veriyle ve kesimden sonrası gizlenerek) hesaplandı, farkın sıfır olduğu doğrulandı.
- Seçim ölçütü olarak kuşkulu durumlarda **LOFO** kullanıldı (ör. Ajan C: "en düşük LOFO MAE"; R2-A4: k ve katsayılar 2 katta seçilip 3.'de ölçüldü).
- Doğrulama ile test arasındaki mutlak fark (ör. 36,26 → 42,09) dönem farkından gelir: doğrulama yaz, test Eylül–Aralık yoğun sezonudur. Karşılaştırmalar her zaman aynı bölüm içinde yapılmalıdır.
- Küçük bir not: `ensemble` için ajan entegrasyonundaki test MAE'si 42,117, `python -m src.pipeline` ile yeniden eğitilmiş tablodaki 42,058'dir (eğitim yinelemesindeki küçük farklar ve Denetim bölümündeki düzeltmeler). Bu raporda tablo ve şekiller `results/model_comparison.csv` değerlerini kullanır.

---

## 3. Tur 1 sonuçları (günlük hata, `ensemble`)

![Adım adım iyileştirme](figures/iyilestirme_adimlari.png)

**Ajan A — öznitelik (tek başına seçilmedi; B ile birleşik halde entegrasyonda kullanıldı).** 17 öznitelik grubu denendi (EWM, geçen yıl, dağılım, son satış, gecikme vb.). En iyi küme (geçen yıl + EWM öznitelikleri, takvim sütunları `dom`, `month`, `is_weekend` çıkarılmış) doğrulama MAE'sini 37,123'ten 36,721'e indirdi (3 tohum ortalaması 37,137 → 36,780). **Testte bu kazanç taşınmadı:** 42,727 → 42,892. Hiçbir grup tek başına 0,3 MAE'den fazla kazandırmadı; öznitelik seti zaten doymuş.

**Ajan B — kayıp ve ayar (seçildi: Tweedie 1,9 + 180 gün zaman ağırlığı).** 48 doğrulama deneyi yapıldı. Kayıp yüzeyi çok düz: makul tüm kayıplar 36,6–36,8 aralığında; saf L2 (45,47) ve Poisson (40,35) belirgin kötü. Tweedie gücü arttıkça MAE düştü (1,1: 38,69; 1,7: 37,12; 1,9: 36,96); 180 günlük yarı ömürlü zaman ağırlığı en tutarlı küçük kazancı verdi (36,96 → 36,71). Optuna ile hiperparametre araması 0,01 MAE'lik, yani gürültü düzeyinde kazanç getirdi: hiperparametreler darboğaz değil. Ölçek katsayısı (0,85) testte yararlı olmadı (42,68 yerine ölçeksiz 42,60), bu yüzden final modelde kullanılmadı. Doğrulama MAE (ölçeksiz) 37,12 → 36,71.

**Ajan C — ensemble (seçildi: LightGBM×5 tohum + medyan).** Üyeler: 5 tohumlu LightGBM, XGBoost, medyan hedefli LightGBM'ler, MA-28, açık gün ortalaması ve açık gün medyanı. Bulgular: 5 tohum 37,123 → 37,015; XGBoost ızgarada her harmanda 0 ağırlık aldı; en güçlü çeşitlilik kaynağı **medyan tabanlı tahmin** (MM-28 tek başına 36,847 ile tek LightGBM'i geçti). Ağırlık eğrisi 0,4–0,7 arasında düz. En düşük LOFO MAE'yi veren (36,624) tek serbest parametreli harman seçildi. Global ölçek ve segment ölçeği LOFO'da kazancını yitirdi (aşırı uyum işareti), seçilmedi.

**Entegrasyon** (`experiments/integrate/`): A ve B'nin kazanımları C'nin harman hattıyla birleştirildi. Adaylar: R (yalnızca 5 tohum), B (+ Tweedie 1,9 ve zaman ağırlığı), AB (+ EWM ve geçen yıl öznitelikleri). Doğrulamada tek başına MAE sırasıyla 37,00 / 36,70 / 36,50, medyanla harmanlanmış hali 36,52 / 36,38 / 36,26 ve LOFO MAE 36,62 / 36,40 / 36,29 oldu; **AB + medyan (ağırlık 0,4)** en iyi LOFO'yu verdiği için seçildi (`ensemble`).

| Test (tek seferlik) | MAE | WAPE (%) |
|---|---:|---:|
| Önceki final (referans yeniden üretimi) | 42,73 | — |
| R: 5 tohum | 42,50 | 79,4 |
| B: + Tweedie 1,9 ve zaman ağırlığı | 42,26 | 78,8 |
| AB: + EWM / geçen yıl | 42,61 | 79,4 |
| **AB + medyan 0,4 (`ensemble`)** | **42,12** | **78,6** |

Kaynak: `experiments/integrate/test_results.csv` ve `results/iyilestirme_adimlari.csv`. Not: testte B + medyan (41,91) ve R + medyan (41,85) AB + medyan'dan biraz iyi görünüyor; seçim kuralı gereği teste bakılarak seçim değiştirilmedi. Doğrulamadaki iyileşme adım adım düzgün (37,12 → 36,26), testte ise AB adımı (EWM / geçen yıl) tek başına kötüleşme gösteriyor; fark gürültü düzeyinde.

**Tur 1 sonucu:** `ensemble` test MAE 42,09, WAPE %78,5; önceki finale göre −%1,4. Kazanç küçük ve her katta tutarlı değil (aşağıda).

---

## 4. Tur 2 sonuçları (toplam talep, `ensemble_total`)

Tur 1 sonunda `ensemble`'ın Bias'ı 0,47 idi: toplam talebin yarısından azı tahmin ediliyor. MA-28 gibi basit bir yöntem bile 28 günlük toplamda (WAPE_28g %43,2) `ensemble`'dan (%54,3) daha iyi. Tur 2'de dört ajan bu soruna farklı yönlerden baktı. Tüm sayılar aşağıda ilgili `SONUC.md` dosyalarındandır ve aksi belirtilmedikçe doğrulama katlarına aittir.

**R2-A1 — ufuk kovaları (seçilmedi).** Yakın günler için daha taze öznitelikli ayrı modeller (1–7, 8–14, 15–21, 22–28. gün kovaları) denendi. Kova sayısı arttıkça MAE hafifçe kötüleşti (tek kova 36,311; 4 kova 36,390; 7 kova 36,601; mevcut final 36,262). En iyi kovalı varyant (B4) doğrulamada mevcut finali geçemedi (36,325 ve 36,262), bu yüzden entegrasyon önerisi yoktur. Kural gereği yalnızca bu varyant için bir kez çalıştırılan testte MAE 41,66 çıktı (sayı olarak `ensemble`'dan iyi görünüyor, ancak doğrulamada üstünlüğü olmadığı için seçilmedi; bu test sonucuna bakarak seçim yapmak kuralı bozardı). Yan bulgu: Tweedie gücünü 1,5'e indirmek WAPE_28g'yi iyileştiriyor (59 → 54,5) ama MAE'yi 0,2–0,3 kötüleştiriyor.

**R2-A2 — fatura/toptan ayrıştırma (seçilmedi).** Fatura kalemlerinden satır sayısı, müşteri sayısı ve toptan (miktarı ürünün %95 yüzdeliğini aşan) sipariş sinyalleri çıkarıldı; talep "baz + toptan beklentisi" olarak ayrıştırıldı. Yeni kalem öznitelikleri tek başına işe yaramadı (36,311 → 36,268, gürültü). Kazanç yalnızca toptan beklentisini tahmine eklemekten geldi ve açık bir ödünleşimdir: λ arttıkça WAPE_28g ve Bias iyileşir, günlük MAE kötüleşir. MAE'nin en fazla %3 kötüleşmesi kısıtıyla seçilen varyant (λ = 0,5) testte MAE 42,12 → 42,49, WAPE_28g 54,21 → 49,77, Bias 0,47 → 0,54 verdi. WAPE_28g yine MA-28'in (43,17) gerisinde kaldığı için seçilmedi.

**R2-A3 — 150–500 ürünle global model (test çalıştırılamadı, seçilmedi).** Eğitim 150, 300 ve 500 ürüne genişletildi, değerlendirme aynı 50 üründe kaldı. Daha çok ürün günlük MAE'yi iyileştirmedi (N500 en kötü), ancak Bias ve WAPE_28g belirgin iyileşti (WAPE_28g 59,45 → 44,24, N500). 50 ürüne ×5 ağırlık veren N150 varyantı doğrulamada MAE'de en iyi (36,257) ve WAPE_28g 55,85 oldu; ama bu kazanç tohum gürültüsü düzeyinde. **Bu ajanın test değerlendirmesi otomatik izin denetimi tarafından reddedildiği için çalıştırılamadı; dolayısıyla hiçbir test sonucu yoktur ve yöntem entegre edilmedi.** Düşük maliyetli N150/N300 varyantları ileride değerlendirilebilir.

**R2-A4 — yanlılık ve toplam modeli (seçildi: `ensemble_total`).** Ortalama hedefli günlük modeller (Tweedie güçleri, Poisson), düz çarpan (k) ve doğrudan toplam modeli denendi. Bulgu: günlük MAE ≤ 38,0 ile WAPE_28g < 39,30 (MA-28) doğrulamada birlikte sağlanamadı; WAPE_28g'yi MA-28'in altına indiren her aday günlük MAE'yi 38,8–40 aralığına çıkardı. Salt çarpan seviye hatasını düzeltemedi. Bu yüzden **iki çıktı** önerildi. Seçilen: T̂ = (Poisson + MA-28 + doğrudan toplam modeli) / 3, k = 0,95, β = 0,8; toplam, günlük `ensemble` şekline `gün = ensemble × (T̂ / Σ ensemble)^β` ile dağıtılır. Seçim yalnızca doğrulamada ve LOFO ile yapıldı (LOFO: MAE 39,40, WAPE_28g 38,47). Doğrulamada WAPE_28g 59,02 → 38,01 ve Bias 0,414 → 0,695; testte (bir kez) WAPE_28g %39,2 (MA-28: %43,2), Bias 0,725 ve MAE 42,12 → 44,07. Yeniden üretilmiş tabloda (`results/model_comparison.csv`, Denetim bölümündeki düzeltmelerden sonra) bu değerler WAPE_28g %39,4, Bias 0,73, MAE 44,14'tür.

**İki ölçüt arasındaki ödünleşim.** Aşağıdaki şekil, her modeli günlük MAE (yatay) ve WAPE_28g (dikey) eksenlerinde gösterir; sol alt köşe her iki ölçütte de iyidir. `ensemble` günlük ölçütte, `ensemble_total` toplam ölçütte öndedir; hiçbir model iki ölçütte birden en iyi değildir.

![İki ölçüt ödünleşimi](figures/iki_olcut_odunlesimi.png)

**Toplam talepteki düşük tahmin.** Tüm test gününün toplamında önceki final talebin %63'ünü, `ensemble` %47'sini, `ensemble_total` %72'sini tahmin ediyordu (`results/predictions.parquet` ve önceki finalin test tahminlerinden). Bu açık tahmin edilemeyen toptan siparişlerden kaynaklanıyor. Aşağıdaki şekil Tur 3'te güncellendi ve `stock` çıktısını da gösteriyor (önceki final şekilden çıkarıldı).

![Haftalık toplam talep ve düşük tahmin](figures/toplam_talep_yanlilik.png)

**Hangi çıktı ne için kullanılmalı (Tur 3 sonrası güncel):** günlük grafik ve günlük MAE raporu için `ensemble`; sipariş miktarı ve güvenlik stoku için `stock` (Tur 3; `src/inventory/policy.py` `pred_stock`'u, yoksa `pred_total`'ı kullanır). `ensemble_total` karşılaştırma için tutulur.

---

## 5. Kat bazında sonuçlar

Günlük MAE, test katlarına göre (`results/predictions.parquet`; önceki final için `experiments/agent_c/SONUC.md` referansı):

| Model | Kat 1 (17 Eyl–14 Eki) | Kat 2 (15 Eki–11 Kas) | Kat 3 (12 Kas–9 Ara) |
|---|---:|---:|---:|
| Önceki final (LightGBM) | 38,47 | 46,86 | 42,86 |
| **ensemble** | **37,11** | **46,11** | 42,95 |
| ensemble_total | 39,77 | 48,56 | 44,08 |
| stock (Tur 3) | 46,39 | 53,56 | 49,23 |
| MA-28 açık gün (`ma_28_open`) | 45,94 | 53,69 | 48,23 |
| MA-28 | 49,00 | 56,76 | 55,69 |

`ensemble` önceki finale göre 1. katta −%3,5, 2. katta −%1,6 daha iyi; **3. katta (Noel dönemi) +%0,2 ile iyileşme yok.** `ensemble` ve `ensemble_total` üç katın hepsinde MA-28'den günlük MAE'de çok daha iyi; `stock` günlük MAE'de MA-28 açık gün ile başa baş (46,39 / 53,56 / 49,23 ve 45,94 / 53,69 / 48,23) ve günlük hata için tasarlanmadı, toplam seviye içindir.

![Önceki final ve ensemble, kat bazında MAE](figures/once_sonra_katlar.png)

Segment bazında (`results/segment_metrics.csv`) `ensemble` WAPE %74,0 (erratic, 29 ürün) ve %84,9 (lumpy, 21 ürün); `ensemble_total` %77,3 ve %89,7. Bias erratic için 0,55 / 0,78, lumpy için 0,34 / 0,63 (`ensemble` / `ensemble_total`): düşük tahmin lumpy (en düzensiz) ürünlerde en şiddetli.

---

## 6. Sınırlamalar

- **Yalnızca 3 doğrulama (Tur 1-2), 6 dev (Tur 3) ve 3 test katı var.** Katsayılar (k = 0,95, β = 0,8, medyan ağırlığı 0,4) küçük örneğe dayanıyor; her yeni dönemde yeniden doğrulanmalı. Kat sayısı az olduğu için 0,1–0,3 MAE'lik farklar gürültü düzeyindedir.
- **Bias hâlâ 1'in altında.** Toptan siparişler öngörülemez; hiçbir model Bias'ı 1'e çıkaramadı (`ensemble_total` 0,73). WAPE_28g'nin düşmesi toplamı tam tutturmaktan çok, küçük ürünlerde mutlak hatayı azaltmaktan geliyor.
- **Önceki finale göre kazanç küçük** (−%1,4) ve 3. katta yok; basit MM-28 (42,57) günlük MAE'de LightGBM'e (42,75) çok yakın.
- **Ufuk kovaları** testte (41,66) daha iyi görünse de doğrulamada geçemediği için seçilmedi; bu karar kurala bağlı kalmak içindir, kovalar için üstünlük kanıtlanmış değildir.
- **R2-A3 (150–500 ürün)** test edilemedi; yöntem hakkında test sonucu yoktur.
- **Ensemble'ın MM-28'e üstünlüğü çok küçük.** `ensemble` (42,06), basit `mm_28_open` modelinden (42,57) yalnızca ~%1 iyi; karmaşık modelin günlük MAE'ye net katkısı bu veride çok sınırlıdır (denetçi notu).
- **Random Forest toplam ölçütlerde `ensemble_total`'a yakın.** WAPE_28g'de (39,9 / 39,4) ve Bias'ta (0,98 / 0,73) Random Forest, `ensemble_total` ile başa baş ve Bias'ta daha iyidir; yalnızca günlük MAE'de (49,50 / 44,14) belirgin geridedir. Toplam çıktı için ensemble_total'ın üstünlüğü WAPE_28g'de kesin değildir (denetçi notu).
- **`ma_28` taban modeli kapalı günlerde sıfırlanmıyor.** Diğer modeller (ve `mm_28_open`) kapalı günlerde 0 tahmin eder; `ma_28` etmez. MAE karşılaştırmasında ona haksız bir dezavantaj verir ve "MA-28'e göre %10 iyileşme" ölçütünü kolaylaştırır. Bilinçli olarak düzeltilmedi; Tur 3'te adil taban olarak `ma_28_open` (son 28 açık gün ortalaması × `is_open`) eklendi, mevcut `ma_28`'e dokunulmadı (adil medyan tabanı `mm_28_open`, ona göre kazanç ~%1).
- **Ürün kümesi** (en çok satan 50) tüm dönem satışına göre seçildi; hafif ileriye bakma ve seçilim yanlılığı içerir. Test dönemi Eylül–Aralık yoğun sezondur; sonuçlar başka dönemlere doğrudan taşınmamalı.
- **Güvenlik stoku**: ürün bazlı σₑ hâlâ günlük kalıntılardan hesaplanıyor; toplam çıktının yanlılığını (0,73) yansıtmıyor. (Bu turda bilinçli olarak değiştirilmedi; bkz. Sonraki adımlar.)

---

## 7. Sonraki adımlar

1. **Yanlılığı doğrudan hedefleyen tahmin:** kuantil veya olasılıksal tahmin (ör. talebin %80–95 kantili); böylece "ortalama mı, medyan mı" ikilemi yerine stok politikasının ihtiyacı olan kantil doğrudan öğrenilir.
2. **Stok simülasyonu (TÜBİTAK hipotezi H2):** `ensemble` ve `ensemble_total` ile aynı geçmiş dönemde stok politikasını çalıştırıp **stoksuzluk günlerini** ve stok maliyetini ölçmek; WAPE_28g'nin gerçekten daha az stoksuzluk getirdiği kanıtlanmalı.
3. ~~`src/inventory/policy.py` içinde `d_l` ve `d_lr` değerlerini toplam çıktıdan almak~~ (Tur 3'te yapıldı: `pred_stock`); `residual_std`'yi 28 günlük toplam kalıntısından hesaplamak hâlâ açık.
4. Daha çok katla (ör. 6–8 doğrulama katı) k, β ve medyan ağırlığını yeniden doğrulamak; katsayıları her dönem otomatik yenilemek.
5. R2-A3'ün test değerlendirmesini (N150, 50 ürüne ×5 ağırlık) çalıştırıp WAPE_28g'ye katkısını ölçmek.
6. **Güvenlik stoku σₑ'sini 28 günlük toplam kalıntısından hesaplamak** (denetim G maddesi; bu turda yapılmadı): şimdiki σₑ günlük kalıntıya dayanıyor ve toplam çıktının hatasını yansıtmıyor.
7. `yoy_mean_28` özniteliğindeki kenar etkisini (`rolling(center=True)`) düzeltmek (Ajan A notu; doğrulamada etkisi nötr).

---

## 8. Üretilen dosyalar

- Şekiller: `reports/figures/*.png` (7 adet; Tur 3: `hedef_karsilastirma.png`, güncellenen `toplam_talep_yanlilik.png`); `python reports/make_figures.py` ile üretilir.
- Tablolar: `results/model_comparison.csv`, `results/segment_metrics.csv`, `results/iyilestirme_adimlari.csv`, `results/forecast_next_28d.csv` (`pred`, `pred_total`, `pred_stock`); veri: `data/processed/lines.parquet` (kalem tablosu).
- Ajan notları: `experiments/{agent_a,agent_b,agent_c,integrate,r2_a1,r2_a2,r2_a3,r2_a4}`; Tur 3: `experiments/r3/{eda,l1,l2,l3,combo,hybrid}`.

---

## 9. Denetim ve düzeltmeler (bağımsız denetim sonrası)

Bağımsız bir denetim (ayrı betiklerle, sıfırdan yeniden üretim) şunları **doğruladı**: (i) sızıntı testleri geçiyor (kesim sonrası qty'nin silinmesi öznitelikleri ve toplam çıktıyı değiştirmiyor); (ii) seçim sürecinde test katları kullanılmamış (k, β, medyan ağırlığı yalnızca doğrulama katlarında seçildi); (iii) tablodaki sayılar byte düzeyinde yeniden üretiliyor. Denetimin bulduğu sorunlar ve düzeltmeleri:

| # | Önem | Sorun | Düzeltme | Sayısal etki |
|---|---|---|---|---|
| A | Orta | Kenar çubuğundan yüklenen CSV'de (`date,item_id,qty,price`) `is_open` yok; `fit_total_final` → `_wide` pivotu `KeyError` veriyordu | `src/data/clean.py::ensure_is_open`: o tarihte hiçbir üründe satış yoksa kapalı = 0; ensemble ve toplam yolu aynı yardımcıyı kullanır; uygulama CSV'yi okur okumaz çağırır | Test: is_open'sız veriyle `fit_final` + `fit_total_final` + `predict_future` çalışıyor |
| B | Orta | Toplam modelinde MA-28 kaynağı `son 28 satır ort. × 28` idi; ufuktaki kapalı günleri yok sayıyordu (gerçek pencerede 13 kapalı gün) | `ma28 = son 28 gündeki AÇIK günlerin ortalaması × ufuktaki açık gün sayısı`. Poisson (tahmini `is_open` ile çarpılıyor) ve doğrudan toplam modeli (hedef/öznitelikler açık gün sayısına göre normalleştirilmiş: `base = ort.açık-gün × n_open_t`) zaten takvimi görüyordu | Gerçek pencere (2011-12-10 → 2012-01-06, 15 açık gün): MA-28 kaynak toplamı 82.352 → 51.470; Poisson 25.828; toplam modeli 44.366; T̂ toplamı 48.306 → 38.527; `pred_total` toplamı 40.968 → 33.992 (aynı pencerenin geçen yıl gerçek satışı: 33.821). Backtest katlarında kapalı gün az olduğundan etkisi küçüktür |
| C | Küçük | `price_rel` paydası `p_lag`'in ürün bazında TÜM-zaman ortalamasıydı (kesim sonrası fiyatlar dahil) | Payda = `p_lag`'in o güne kadarki genişleyen ortalaması. Testte kesim sonrası `qty` ve `price` NaN yapılınca kesim..kesim+28 arası **tüm** öznitelikler birebir aynı. `backtest.run_ml`'in total modeline maskesiz `feat` vermesi artık gereksiz: maskeli ve maskesiz `feat` ile toplam çıktı birebir aynı (test) | `ensemble` 42,09 → 42,06; `ensemble_total` 44,03 → 44,14 (WAPE_28g 39,3 → 39,4). Denetçinin fiyat-maskeli ölçümü (42,12 / 44,07 / 39,2) ile aradaki ≤0,07 MAE'lik fark ayrıştırılmadı (bu turdaki diğer düzeltmeler D, E, B ve eğitim yinelemesi olası kaynaklardır) |
| D | Küçük | Gelecek günlerde `is_open` kuralı geçen yılın aynı ay-gününün kapalı olmasını kopyalıyordu; geçen yıl cumartesiye denk gelen tarihler yanlışlıkla kapalı sayılıyordu | Kapalı = kapalı haftanın günü (cumartesi) VEYA geçmişte aynı ay-gün, kapalı haftanın günlerine denk GELMEYEN yıllarda kapalıydı (tatil kapanışı) | Kural tahmini ile gerçek `is_open`: 3 test katı (84 gün) 11 → 0 hata; 3 doğrulama katı (84 gün) 14 → 2; haftalık kesimlerle 1.400 gün 230 → 56. Gerçek pencerede kapalı gün sayısı 13 = 13 (değişmedi). Kalan hatalar kural dışı tatiller (ör. Paskalya) |
| E | Küçük | `fill_missing_days` `price.bfill()` ile gelecekteki fiyatı satış başlamadan önceki günlere yazıyordu | Yalnızca `ffill`; ilk satıştan önce fiyat NaN kalır (öznitelikler `fillna(0)` ile işler) | `daily.parquet`: 881 fiyat NaN (50 ürünün ilk satıştan önceki günleri), qty ve `is_open` birebir aynı. Test: NaN fiyat öznitelikleri bozmuyor |
| F | Kozmetik | `Recommendation` alanları numpy tipinde dönebiliyordu | Alanlar `float()` ile Python float | Test eklendi |

**Yeniden üretim.** Düzeltmelerden sonra `python -m pytest -q` (25 test) ve `ruff check src app tests reports` temiz; `python -m src.pipeline`, `python -m src.models.train` ve `python reports/make_figures.py` yeniden çalıştırıldı; bu raporun tüm tablo sayıları yeni `results/model_comparison.csv` ile tutarlıdır. k = 0,95 ve β = 0,8 eski MA-28 formülüyle seçilmişti; **yeniden seçilmedi**, yalnızca etkisi ölçüldü (backtest katlarında B'nin etkisi küçük). Doğrulamada seçilmiş k ve β'nın yeni MA-28 ile yeniden doğrulanması Sonraki adımlar arasındadır. Not: bu turda yalnızca sonuçlar yeniden üretildi; Bölüm 3–4'teki doğrulama katı sayıları (ör. 36,26; 38,01) ve `experiments/` çıktıları eski koddan olup değiştirilmemiştir.

---

## 10. Önceki sürüm (kısa)

Önceki raporda final model LightGBM idi (Tweedie, ayarlı): test MAE **42,68**, WAPE **%79,7**, MA-28'e göre %20,7 iyileşme. Önceki tablo:

| Model | MAE (adet/gün) | RMSE | MAPE (%) | WAPE (%) |
|---|---:|---:|---:|---:|
| LightGBM (Tweedie, ayarlı) | 42,68 | 144,73 | 240,4 | 79,7 |
| XGBoost (Tweedie, ayarlı) | 44,03 | 146,00 | 257,8 | 82,3 |
| Random Forest (ayarlı) | 50,42 | 142,67 | 455,0 | 94,3 |
| MA-28 | 53,82 | 146,95 | 319,7 | 100,6 |
| MA-7 | 57,02 | 150,44 | 315,1 | 107,6 |
| Persistence | 58,26 | 159,46 | 315,2 | 109,3 |
| Mevsimsel Naive (7) | 60,01 | 178,43 | 387,6 | 113,6 |

WAPE'nin ~%80 olması bir toptancı perakendecisinin düzensiz talebinden kaynaklanır (tek günde 11.124 adet görülüyor): 50 ürünün 29'u erratic, 21'i lumpy; baseline'ların hepsi %100'ün üstünde. MAPE yalnızca satış olan günlerde hesaplandığı ve küçük satışlarda patladığı için ana metrik olarak MAE ve WAPE kullanılır.

### Ö.2 Önceki sprintte yapılan değişiklikler ve etkileri

#### Ö.2.1 Hata düzeltmeleri
| Sorun | Etki | Çözüm |
|---|---|---|
| İptal faturaları yalnızca **aynı gün** + ürün + adet ile eşleşiyordu | Gerçek veride iptal ile satış arası medyan **11 gün**; iptallerin çoğu kaçıyor, ayrıca müşteriye bakılmadığı için yanlış satış silinebiliyordu | Aynı **müşteri** + ürün + adet, satış iptalden önce ve en fazla 90 gün önce (`merge_asof`). Müşterisiz iptaller için eski kural yedek |
| Streamlit'te gelecek günlerin fiyatı NaN → `price_rel` 0'a dönüyordu | Model eğitimde ≈1 gördüğü değeri tahminde 0 olarak alıyordu | Fiyat özniteliği 28 gün geriye kaydırıldı: gelecek fiyata hiç ihtiyaç yok. Backtest'teki küçük "gelecek fiyat" sızıntısı da böylece kapandı |
| LightGBM `tweedie`, XGBoost `squarederror` kaybıyla eğitiliyordu | Karşılaştırma adil değildi | İkisi de Tweedie |
| Cumartesi ve Noel kapanışı günleri sıradan "0 satış" sayılıyordu | 135 kapalı gün modelin talep örüntüsünü bozuyordu | `is_open` özniteliği (o gün hiç fatura kesilmemişse kapalı). Kapalı günlerde tahmin 0; gelecek günler için geçmiş takvimden çıkarılıyor |

#### Ö.2.2 Yeni öznitelikler (doğrulama katlarında seçildi)
| Deney (LightGBM, doğrulama katları) | MAE |
|---|---:|
| Başlangıç öznitelik seti | 41.03 |
| + `yoy_mean_28` (geçen yıl aynı dönem) | 39.78 |
| + `store_roll_28`, `store_rel` (mağaza geneli talep) | 40.29 |
| + `nz_rate_28` (satış olan gün oranı) | 40.72 |
| + `roll_mean_91` | 40.83 |
| Hepsi + hedefin ürün bazında %99'da kırpılması | **38.91** |
| Hepsi + kırpma + hiperparametre ayarı | **37.07** |

Kırpma yalnızca **eğitim** hedefine uygulanıyor; testte gerçek değerler kullanılıyor.

#### Ö.2.3 Hiperparametre ayarı
Rastgele arama (`python -m src.models.tune`): LightGBM 30, XGBoost 20, Random Forest 8 deneme.
Seçilen parametreler `configs/tuned_params.yaml` dosyasında, tüm denemeler `results/tuning_trials.csv` dosyasında.
`load_config()` bu dosyayı otomatik okuyor.

| Model | Varsayılan (doğrulama MAE) | Ayarlı |
|---|---:|---:|
| LightGBM | 39.22 | 37.07 |
| XGBoost | 39.26 | 37.80 |
| Random Forest | 46.35 | 45.45 |

---

### Ö.3 Öznitelik önemi (LightGBM, gain %)

`is_open` 22.0 · `dow` 13.4 · `roll_mean_28` 6.2 · `roll_mean_91` 5.3 · `store_roll_28` 4.9 · `store_rel` 4.9 ·
`item_code` 4.4 · `weekofyear` 4.0 · `roll_mean_7` 3.9 · `price_rel` 3.9 · … · `is_holiday` 0.9
(tam liste: `results/feature_importance.csv`)

Takvim (açık/kapalı, haftanın günü) ve düzleştirilmiş geçmiş seviye öne çıkıyor; tek tek lag'ler daha az katkı veriyor.
SHAP analizi Sprint 5 planında ayrıca yapılabilir.

---

### Ö.4 Önceki sürümün sınırlamaları ve sonraki adımları
- **Güvenlik stoku σₑ'si yüksek:** ürün bazlı σₑ medyanı ≈ 58 adet/gün. Lumpy ürünlerde normal dağılımlı
  `SS = z·σₑ·√L` formülü güvenlik stokunu 28 günlük tahminin birkaç katına çıkarabiliyor. Sprint 6'da artık
  dağılımı (Q-Q) incelenmeli; ampirik kantil veya segment bazlı politika değerlendirilmeli.
- Test dönemi Eylül–Aralık 2011 (yılın en yoğun dönemi); doğrulama dönemi yaz ayları. Bu fark, doğrulama ve
  test MAE'leri arasındaki boşluğun bir kısmını açıklıyor.
- Model ve tahminler `.gitignore` gereği repoya girmiyor (`models/*.pkl`, `results/*.parquet`); `make train`
  ile ≈ 10 saniyede yeniden üretiliyor.

> **Not:** `laesta` dalındaki `reports/model_benchmark_raporu.md` ve `results/model_comparison.csv` tablosu
> "Online Retail II" başlığı taşıyor, ancak sayılar (LightGBM MAE 5.442, MA-28 6.398 …) `make demo`
> **sentetik** verisinin çıktısıyla aynı. Ara raporda gerçek veri sonucu olarak bu dosyadaki değerler kullanılmalı.
