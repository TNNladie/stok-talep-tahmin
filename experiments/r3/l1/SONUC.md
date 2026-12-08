# L1: Yukarıdan-aşağı sezonsal toplam talep modeli (dev, 6 kat)

Betikler: `model.py` (predict, store_level), `final.py` (tablo + dev_preds + sızıntı testi), `lofo.py` (LOFO), `run3.py` (ızgara), `pseudo.py` (ek sözde katlar). Çıktılar: `dev_results.csv`, `dev_preds.parquet`, `final.log`, `lofo.log`. `test` çalıştırılmadı.

## Model
1. **Mağaza (50 ürün toplamı)**: küçük kalem (<500 adet) serisinin son 28 açık gün seviyesi × (hedef günlerin yıl-önü [t-364] yumuşak seviyesi / son 28 açık günün yıl-önü seviyesi)^gamma (21 günlük merkezli hareketli ortalama, oran [0.6, 1.8] kırpılı) + büyük kalem (≥500) beklentisi (son 365 gün açık gün ortalaması × bm=1). Haftanın günü profili × is_open.
2. **Ürünlere**: küçük parça payı = son 28 gün küçük kalem payı × ürün sezon çarpanı (log oran mağaza oranına büzülmüş, n/(n+k), k=10000, 56 günlük yumuşatma); büyük parça payı = 0.5 × tüm geçmiş büyük kalem payı + 0.5 × küçük pay.
3. Günlere: dow profili × is_open (kapalı gün 0).
**Q4 2010 katları**: yıl-önü verisi yok (veri 2009-12-01'de başlıyor; kesimlerin hedef pencereleri ve son-pencere yıl-önü karşılıkları Eki–Kas 2009'a düşüyor) → sezon oranı = **1** (kod bunu otomatik yapar: yıl-önü penceresinde NaN varsa 1). Aralık 2009 tek başına kullanılamadı (payda penceresi yok). Yani Q4 dev katlarında sezon mekanizması **hiç sınanamıyor**; q4 sonuçları yalnızca "düz seviye + büyük kalem beklentisi" başarısıdır.

## Deney tablosu (dev; Bias / WAPE_28g / WEEK_STORE_WAPE / MAE)
| varyant | tüm | q4 | summer |
|---|---|---|---|
| **L1_secilen** (thr500, bm1, win28, gamma1, bmix.5, ürün sezonu k=1e4) | 0.928 / 42.9 / 21.9 / 56.7 | 0.815 / 45.0 / 22.5 / 68.3 | 1.041 / 40.8 / 21.4 / 45.1 |
| ürün sezonu kapalı | 0.928 / 43.0 / 21.9 / 56.7 | 0.815 / 45.0 / 22.5 / 68.3 | 1.041 / 40.9 / 21.4 / 45.2 |
| gamma=0 (sezonsuz) | 0.930 / 43.3 / 22.3 / 56.8 | 0.815 / 45.0 / 22.5 / 68.3 | 1.046 / 41.5 / 22.1 / 45.3 |
| bm=1.2 | 0.970 / 44.3 / 21.8 / 58.0 | 0.846 / 45.3 / 20.9 / 69.5 | 1.093 / 43.3 / 22.8 / 46.5 |
| win=56 | 0.934 / 44.0 / 23.0 / 56.7 | 0.795 / 44.9 / 22.6 / 67.6 | 1.073 / 43.1 / 23.5 / 45.8 |
| thr200, bmix1 | 0.932 / 44.0 / 22.7 / 57.8 | 0.798 / 45.8 / 23.7 / 69.2 | 1.066 / 42.2 / 21.7 / 46.4 |
| ref ma28 | 0.939 / 43.2 / 21.3 / 59.9 | 0.900 / 43.1 / 20.1 / 74.1 | 0.978 / 43.2 / 22.5 / 45.7 |
| ref ensemble_total | 0.678 / 41.0 / 33.6 / 52.2 | 0.662 / 43.9 / 35.2 / 65.6 | 0.695 / 38.8 / 31.9 / 38.0 |

Kat bazlı (seçilen): Bias [0.738, 0.805, 0.901 | 1.185, 0.959, 0.978]; MAE [63.7, 78.9, 62.2 | 40.5, 49.2, 45.7].

**goal_check (seçilen)**, hedefler: 0.90≤Bias≤1.10, WAPE_28g≤30, WEEK≤22 (harness kodunda 15; orkestratör eşiği 22):
- tüm: Bias 0.928 ✔, WAPE_28g 42.9 ✘, WEEK 21.9 ✔(22'ye göre; harness 15'e göre ✘), MAE 56.7 ✘ (hedef değil, ikincil)
- q4: Bias 0.815 ✘, WAPE_28g 45.0 ✘, WEEK 22.5 ✘ (22'ye çok yakın)
- summer: Bias 1.041 ✔, WAPE_28g 40.8 ✘, WEEK 21.4 ✔

## LOFO (bir kat dışarıda; kayıp = 0.5·WAPE_28g + WEEK + 40·|Bias−1|, kat başına)
Izgara 96 yapılandırma (thr {200,500} × bm {0.8–1.4} × win {28,56} × gamma {0,.5,1} × bmix {.5,1}). 6 LOFO turundan 4'ünde tam-veri seçimiyle aynı yapılandırma seçildi (kat 3 yaz-1'de bm=1.4,gamma=0 seçildi; kat 5'te bm=1.2). LOFO ortalama kayıp 52.7 vs tam-veri içi 48.7 (fark 4: kat 3 elenince bm/gamma kayıyor; seçilen yapılandırma kat 3'te 55.7, LOFO seçimi 77.0 → seçilen yapılandırma kararlı ve kat 3 tek ayrık nokta). Ayrıntı: `lofo.log`. Çözünürlük: 6 kat, yani kanıt zayıf.

## Ek kontroller
- Ürün sezonu (k) yalnızca yıl-önü olan katlarda etkin; k=500–1500 yaz katlarında WAPE_28g'yi 41→43–47 kötüleştirdi (gürültü), k≥5000 nötr. Q4'te sınanamıyor; Q4 2011 için a priori (EDA: 9 güçlü sezonluk ürün, Spearman 0.49) bırakıldı, `item_season=False` ile kapatılabilir (dev farkı yok).
- Sözde katlar (2011-03-11…08-19 haftalık, hedef ≤2011-09-16, `pseudo.py`): gamma 0/0.5/1 → WEEK 23.6/23.5/24.0, Bias 1.10/1.11/1.12: yaz/bahar düz olduğu için sezon oranı değer katmıyor ama zarar da vermiyor (gamma=1 hafif kötü). Yıl-önü oran mekanizması bu yüzden Q4'te doğrulanamaz; riski: yıl-önü Q4 2010 tepesi (çok büyük toptan haftaları: 34–38 bin) küçük-kalem serisinde de gürültü getirir; 21 gün yumuşatma ve [0.6,1.8] kırpma bunu sınırlar. Test Q4 2011 öncesi bu mekanizmanın etkisini görmek için orkestratör `gamma=0/0.5` ile karşılaştırabilir.
- **Sızıntı**: `_hist_lines` kesim sonrası satırları atar ve `assert max(date)<=cut` içerir; sınama: kesim sonrası lines.qty ×10 ve daily kesim sonrası qty=999 verildiğinde tahmin farkı **0.0** (`final.log`).

## Seçim gerekçesi ve dürüst değerlendirme
- Tutulan: Bias tüm 0.928 ve summer 1.041; WEEK_STORE_WAPE tüm 21.9 / summer 21.4 (≤22), yani referans ma28'e eşdeğer (21.3) ama ensemble_total'dan (33.6) çok iyi; Bias ensemble_total'dan (0.678) çok iyi.
- Tutulmayan: **q4 Bias 0.815** (Q4 2010 katlarında yıl-önü yok, sezon rampası görülemiyor; kat 1-3: 0.74/0.81/0.90 — rampa ilerledikçe düzeliyor); **WAPE_28g 42.9** (hedef 30; ürün düzeyinde 28 günlük toplamda büyük toptan siparişleri kalem bazında tahmin edilemez; oracle mağaza ölçeği de yardım etmiyor, ensemble_total 41.0 ile aynı bantta; ≤30 bu mimariyle gerçekçi görünmüyor); günlük MAE 56.7 (ikincil).
- bm artırmak q4 Bias'ı yükseltir (1.2: 0.846) ama summer'ı 1.093'e çıkarır ve WAPE_28g'yi bozar; q4 Bias açığı seviye ayarıyla değil yalnızca sezon bilgisiyle kapatılabilir → test Q4 2011'de yıl-önü (2010) var, mekanizma orada devreye girecek.
