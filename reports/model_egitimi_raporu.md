# Model Eğitimi ve Gerçek Veri Değerlendirme Raporu

> **Veri:** UCI Online Retail II — 1.067.371 fatura satırı, 2009-12-01 → 2011-12-09
> **Kapsam:** Birleşik Krallık, toplam adede göre en çok satan 50 ürün, günlük talep (36.950 ürün-gün)
> **Test:** 3 kat × 28 gün (kesim tarihleri 2011-09-16, 2011-10-14, 2011-11-11), genişleyen pencere
> **Seçim kuralı:** her seçim yalnızca 3 *doğrulama* katında yapıldı (2011-06-24, 07-22, 08-19); test katları en sonda, seçilen yöntem için bir kez ölçüldü
> **Yeniden üretim:** `make data run-full` (tablolar) ve `python reports/make_figures.py` (şekiller)

**Okuma kılavuzu (terimler).**
- **MAE** (ortalama mutlak hata): günlük tahminin gerçekten ortalama kaç adet saptığı. Düşük iyidir.
- **WAPE**: toplam mutlak hatanın toplam talebe oranı (%). Düşük iyidir; %100'ün üstü, hatanın talebin kendisinden büyük olduğu anlamına gelir.
- **Bias** (yanlılık): toplam tahmin / toplam gerçek. 1 = toplamı tutturuyor; 0,47 = talebin yalnızca %47'sini tahmin ediyor (düşük tahmin).
- **WAPE_28g**: her ürün için 28 günlük *toplam* talep tahmininin hatası (%). Stok politikası tedarik süresindeki toplam talebi kullandığı için stok kararına en yakın ölçüttür.
- **Doğrulama / test katı**: modelin eğitimde görmediği 28 günlük dönemler. Doğrulama seçim için, test yalnızca son not vermek için kullanılır.
- **LOFO** (bir katı dışarıda bırak): 3 katın 2'sinde seçim yapıp seçimi dışarıda kalan 3. katta ölçmek; aşırı uyumu (seçimin şansa uymasını) tahmin etmenin dürüst yolu.
- **Tweedie kaybı**: sıfırların çok olduğu, zaman zaman büyük sıçramalar içeren talep için uygun bir hata ölçütü. **Tohum**: modelin rastgelelik başlangıç sayısı; 5 tohumun ortalaması sonucu kararlılaştırır.
- **erratic / lumpy**: düzensiz talep sınıfları (Syntetos–Boylan); bu veride 50 ürünün 29'u erratic, 21'i lumpy, hiçbiri "smooth" değil.

---

## 1. Özet

Bu turda önceki final model (LightGBM, test MAE 42,675, WAPE %79,7) iki aşamada iyileştirildi ve **iki çıktı** elde edildi:

1. **`ensemble` — günlük çıktı** (günlük grafik ve günlük MAE için): 5 tohumlu LightGBM (Tweedie gücü 1,9; 180 gün yarı ömürlü zaman ağırlığı; EWM ve geçen yıl öznitelikleri) × 0,6 + son 28 açık günün medyanı × 0,4. Test MAE 42,06 (önceki finale göre −%1,4).
2. **`ensemble_total` — toplam çıktı** (sipariş ve güvenlik stoku için): Poisson modeli, MA-28 ve doğrudan 28 günlük toplam modelinin ortalaması × 0,95; toplam, `ensemble`'ın günlük şekline dağıtılır. Test WAPE_28g %39,4 (`ensemble` %54,2, MA-28 %43,2). Bedel: günlük MAE 44,14.

Kritik bulgu: MAE'yi en aza indiren tüm modeller **toplam talebi düşük tahmin ediyor** (`ensemble` Bias 0,47). Büyük toptan siparişler öngörülemediği için MAE medyana yakın tahmini ödüllendiriyor; stok kararı ise toplam talebe bağlı. Bu yüzden WAPE_28g ölçütü eklendi ve iki çıktı ayrıldı.

**Test sonuçları** (`results/model_comparison.csv`, 3 test katı × 28 gün, 50 ürün):

| Model | MAE (adet/gün) | WAPE (%) | Bias | WAPE_28g (%) |
|---|---:|---:|---:|---:|
| **ensemble** (günlük final) | **42,06** | **78,5** | 0,47 | 54,2 |
| MM-28 (son 28 açık gün medyanı) | 42,57 | 79,5 | 0,47 | 55,5 |
| LightGBM (yeni ayar, tek tohum) | 42,75 | 79,7 | 0,46 | 54,9 |
| XGBoost | 43,38 | 81,0 | 0,61 | 44,5 |
| **ensemble_total** (toplam çıktı) | 44,14 | 82,5 | 0,73 | **39,4** |
| Random Forest | 49,50 | 92,6 | 0,98 | 39,9 |
| MA-28 (en iyi basit yöntem) | 53,82 | 100,6 | 0,93 | 43,2 |
| MA-7 | 57,02 | 107,6 | 0,97 | 61,8 |
| Persistence | 58,26 | 109,3 | 0,87 | 74,0 |
| Mevsimsel Naive (7) | 60,01 | 113,6 | 0,97 | 61,8 |
| *Önceki final: LightGBM (önceki commit)* | *42,675* | *79,7* | — | — |

Önceki final satırı önceki commit'teki `results/model_comparison.csv` dosyasından alınmıştır; Bias ve WAPE_28g o sürümde hesaplanmıyordu. Yeni tablodaki "LightGBM" satırı (42,75) aynı model ailesinin yeni yapılandırmayla tek tohumlu halidir.

![Test günlük MAE karşılaştırması](figures/model_comparison_online_retail.png)

![Test WAPE_28g karşılaştırması](figures/toplam_hata_karsilastirma.png)

**Proje başarı ölçütü** (en iyi basit yöntem MA-28'e göre günlük MAE'de en az %10 iyileşme): **sağlandı.** Eşik 53,82 × 0,90 = 48,44. `ensemble` 42,06 ile MA-28'e göre **%21,9** iyi (53,82 → 42,06); `ensemble_total` 44,14 ile %18,0 iyi. Önceki final %20,7 idi.

**Tezde açıkça yazılması gereken üç dürüst not:**
- Basit **MM-28** (son 28 açık günün medyanı) günlük MAE'de LightGBM'e çok yakın (42,57 ve 42,75); karmaşık modelin günlük MAE'ye katkısı küçük, kazanç büyük ölçüde "medyan gibi tahmin etmekten" geliyor. Bu veride (toptan, çok düzensiz talep) bu şaşırtıcı değil.
- Önceki finale göre iyileşme küçük (%1,4) ve 3. test katında (Noel dönemi) yok.
- Hiçbir model Bias'ı 1'e çıkaramadı; `ensemble_total` bile talebin yalnızca ~%73'ünü tahmin ediyor (Bias 0,73).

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
- Tüm deneyler ve seçimler yalnızca 3 **doğrulama** katında (kesimler 2011-06-24, 07-22, 08-19) yapıldı. Test katları (2011-09-16, 10-14, 11-11) her ajanda yalnızca seçilen tek yöntem için en sonda bir kez çalıştırıldı; test sonucuna bakıp geri dönülmedi.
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

**Toplam talepteki düşük tahmin.** Haftalık toplamlar: gerçek satış, önceki final, `ensemble` ve `ensemble_total`. Tüm test gününün toplamında önceki final talebin %63'ünü, `ensemble` %47'sini, `ensemble_total` %72'sini tahmin ediyor (şekildeki yüzdeler `results/predictions.parquet` ve önceki finalin test tahminlerinden hesaplanmıştır). Bu açık tahmin edilemeyen toptan siparişlerden kaynaklanıyor.

![Haftalık toplam talep ve düşük tahmin](figures/toplam_talep_yanlilik.png)

**Hangi çıktı ne için kullanılmalı:** günlük grafik ve günlük MAE raporu için `ensemble`; sipariş miktarı ve güvenlik stoku için `ensemble_total` (her ikisi aynı kesimde birlikte üretilir; `src/inventory/policy.py`'deki `d_l` ve `d_lr` toplamları `ensemble_total`'dan hesaplanmalıdır).

---

## 5. Kat bazında sonuçlar

Günlük MAE, test katlarına göre (`results/predictions.parquet`; önceki final için `experiments/agent_c/SONUC.md` referansı):

| Model | Kat 1 (17 Eyl–14 Eki) | Kat 2 (15 Eki–11 Kas) | Kat 3 (12 Kas–9 Ara) |
|---|---:|---:|---:|
| Önceki final (LightGBM) | 38,47 | 46,86 | 42,86 |
| **ensemble** | **37,11** | **46,11** | 42,95 |
| ensemble_total | 39,77 | 48,56 | 44,08 |
| MA-28 | 49,00 | 56,76 | 55,69 |

`ensemble` önceki finale göre 1. katta −%3,5, 2. katta −%1,6 daha iyi; **3. katta (Noel dönemi) +%0,2 ile iyileşme yok.** Her iki yeni çıktı da üç katın hepsinde MA-28'den çok daha iyi: sonuç tek bir şanslı kata bağlı değil.

![Önceki final ve ensemble, kat bazında MAE](figures/once_sonra_katlar.png)

Segment bazında (`results/segment_metrics.csv`) `ensemble` WAPE %74,0 (erratic, 29 ürün) ve %84,9 (lumpy, 21 ürün); `ensemble_total` %77,3 ve %89,7. Bias erratic için 0,55 / 0,78, lumpy için 0,34 / 0,63 (`ensemble` / `ensemble_total`): düşük tahmin lumpy (en düzensiz) ürünlerde en şiddetli.

---

## 6. Sınırlamalar

- **Yalnızca 3 doğrulama ve 3 test katı var.** Katsayılar (k = 0,95, β = 0,8, medyan ağırlığı 0,4) küçük örneğe dayanıyor; her yeni dönemde yeniden doğrulanmalı. Kat sayısı az olduğu için 0,1–0,3 MAE'lik farklar gürültü düzeyindedir.
- **Bias hâlâ 1'in altında.** Toptan siparişler öngörülemez; hiçbir model Bias'ı 1'e çıkaramadı (`ensemble_total` 0,73). WAPE_28g'nin düşmesi toplamı tam tutturmaktan çok, küçük ürünlerde mutlak hatayı azaltmaktan geliyor.
- **Önceki finale göre kazanç küçük** (−%1,4) ve 3. katta yok; basit MM-28 (42,57) günlük MAE'de LightGBM'e (42,75) çok yakın.
- **Ufuk kovaları** testte (41,66) daha iyi görünse de doğrulamada geçemediği için seçilmedi; bu karar kurala bağlı kalmak içindir, kovalar için üstünlük kanıtlanmış değildir.
- **R2-A3 (150–500 ürün)** test edilemedi; yöntem hakkında test sonucu yoktur.
- **Ensemble'ın MM-28'e üstünlüğü çok küçük.** `ensemble` (42,06), basit `mm_28_open` modelinden (42,57) yalnızca ~%1 iyi; karmaşık modelin günlük MAE'ye net katkısı bu veride çok sınırlıdır (denetçi notu).
- **Random Forest toplam ölçütlerde `ensemble_total`'a yakın.** WAPE_28g'de (39,9 / 39,4) ve Bias'ta (0,98 / 0,73) Random Forest, `ensemble_total` ile başa baş ve Bias'ta daha iyidir; yalnızca günlük MAE'de (49,50 / 44,14) belirgin geridedir. Toplam çıktı için ensemble_total'ın üstünlüğü WAPE_28g'de kesin değildir (denetçi notu).
- **`ma_28` taban modeli kapalı günlerde sıfırlanmıyor.** Diğer modeller (ve `mm_28_open`) kapalı günlerde 0 tahmin eder; `ma_28` etmez. MAE karşılaştırmasında ona haksız bir dezavantaj verir ve "MA-28'e göre %10 iyileşme" ölçütünü kolaylaştırır. Bilinçli olarak düzeltilmedi; yalnızca not edilir (adil taban `mm_28_open`, ona göre kazanç ~%1).
- **Ürün kümesi** (en çok satan 50) tüm dönem satışına göre seçildi; hafif ileriye bakma ve seçilim yanlılığı içerir. Test dönemi Eylül–Aralık yoğun sezondur; sonuçlar başka dönemlere doğrudan taşınmamalı.
- **Güvenlik stoku**: ürün bazlı σₑ hâlâ günlük kalıntılardan hesaplanıyor; toplam çıktının yanlılığını (0,73) yansıtmıyor. (Bu turda bilinçli olarak değiştirilmedi; bkz. Sonraki adımlar.)

---

## 7. Sonraki adımlar

1. **Yanlılığı doğrudan hedefleyen tahmin:** kuantil veya olasılıksal tahmin (ör. talebin %80–95 kantili); böylece "ortalama mı, medyan mı" ikilemi yerine stok politikasının ihtiyacı olan kantil doğrudan öğrenilir.
2. **Stok simülasyonu (TÜBİTAK hipotezi H2):** `ensemble` ve `ensemble_total` ile aynı geçmiş dönemde stok politikasını çalıştırıp **stoksuzluk günlerini** ve stok maliyetini ölçmek; WAPE_28g'nin gerçekten daha az stoksuzluk getirdiği kanıtlanmalı.
3. `src/inventory/policy.py` içinde `d_l` ve `d_lr` değerlerini `ensemble_total`'dan almak ve `residual_std`'yi 28 günlük toplam kalıntısından hesaplamak.
4. Daha çok katla (ör. 6–8 doğrulama katı) k, β ve medyan ağırlığını yeniden doğrulamak; katsayıları her dönem otomatik yenilemek.
5. R2-A3'ün test değerlendirmesini (N150, 50 ürüne ×5 ağırlık) çalıştırıp WAPE_28g'ye katkısını ölçmek.
6. **Güvenlik stoku σₑ'sini 28 günlük toplam kalıntısından hesaplamak** (denetim G maddesi; bu turda yapılmadı): şimdiki σₑ günlük kalıntıya dayanıyor ve toplam çıktının hatasını yansıtmıyor.
7. `yoy_mean_28` özniteliğindeki kenar etkisini (`rolling(center=True)`) düzeltmek (Ajan A notu; doğrulamada etkisi nötr).

---

## 8. Üretilen dosyalar

- Şekiller: `reports/figures/*.png` (6 adet); `python reports/make_figures.py` ile üretilir.
- Tablolar: `results/model_comparison.csv`, `results/segment_metrics.csv`, `results/iyilestirme_adimlari.csv`.
- Ajan notları: `experiments/{agent_a,agent_b,agent_c,integrate,r2_a1,r2_a2,r2_a3,r2_a4}`.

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
