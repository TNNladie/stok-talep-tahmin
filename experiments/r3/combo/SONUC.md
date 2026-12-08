# R3-combo: L1/L2/L3 harmanı (yalnız dev, 6 kat; test ÇALIŞTIRILMADI)

Yöntem: `l1|l2|l3/dev_preds.parquet` hizası doğrulandı (aynı 8400 satır, item/date/fold, qty özdeş). Metrikler `harness_v2._fold_metrics/_agg` ile önbellek tahminlerine uygulandı; L1/L2/L3 raporlanan değerleri birebir yeniden üretildi (aşağıda). Betikler: `blend.py` (ızgara, `blend_grid.csv`), `l2comp.py` (L2 baz/toptan bileşenleri, `l2_components.parquet`), `lam_lofo.py` (λ + LOFO, `lam_grid.csv`), `run_dev.py` (uçtan uca).

## Tekil hatlar (yeniden üretilmiş; tüm / q4 / summer)
| Hat | Bias | WAPE_28g | WEEK_STORE | MAE |
|---|---|---|---|---|
| L1 | 0.928 / 0.815 / 1.041 | 42.9 / 45.0 / 40.8 | 21.9 / 22.5 / 21.4 | 56.71 |
| L2 (λ=1.25) | 0.971 / 0.912 / 1.030 | 38.4 / 40.0 / 36.7 | 19.5 / 18.9 / 20.2 | 59.30 |
| L3 | 0.834 / 0.801 / 0.867 | 39.4 / 45.4 / 33.5 | 22.9 / 23.2 / 22.5 | 56.02 |

## Harman tablosu (ağırlıklı ortalama, adım 0.1; seçilmiş satırlar)
| w1/w2/w3 | Bias (t/q4/su) | WAPE_28g (t/q4/su) | WEEK_STORE (t/q4/su) | MAE | kısıt |
|---|---|---|---|---|---|
| 0/1/0 (L2) | 0.971/0.912/1.030 | 38.38/40.02/36.74 | 19.54/18.87/20.21 | 59.30 | OK |
| 0/0.9/0.1 | 0.957/0.901/1.014 | 37.93/39.92/35.94 | 19.52/18.94/20.10 | 58.83 | OK (q4 Bias marjı 0.001) |
| 0.1/0.9/0 | 0.966/0.902/1.031 | 38.11/39.80/36.41 | 19.51/18.69/20.32 | 58.91 | OK |
| 0.1/0.6/0.3 (W28 en iyi, kısıtsız) | 0.925/0.869/0.982 | 37.62/40.54/34.69 | 19.99/19.99/19.99 | 57.57 | q4 Bias 0.869 YOK |
| 0/0.6/0.4 | 0.916/0.867/0.965 | 37.65/40.81/34.49 | 20.10/20.02/20.18 | 57.56 | q4 Bias 0.867 YOK |
| 0/0/1 (L3) | 0.834/0.801/0.867 | 39.44/45.42/33.46 | 22.89/23.23/22.55 | 56.02 | YOK |
| 1/0/0 (L1) | 0.928/0.815/1.041 | 42.89/45.01/40.78 | 21.93/22.51/21.36 | 56.71 | q4 Bias YOK |

**Kısıtları sağlayan (0.90<=Bias<=1.10 q4 ve summer, WEEK<=22 q4 ve summer) tam 7 aday** (66 doğrusal ızgara + 6 seviye/şekil + 3x66 seviye-harman/şekil): yalnızca L2 ağırlığı >=0.9 olanlar (0/1/0, 0/0.9/0.1, 0.1/0.9/0 ve bunların aynı seviyeli şekil varyantları). Daha çok L3/L1 q4 Bias'ı 0.90'ın altına çeker (L1 ve L3 q4'te 0.80-0.82). En iyi fizibil = 0/0.9/0.1 (W28 37.93), L2 saf'a göre kazanç **0.45 puan (<0.5)**.

Seviye/şekil birleşimleri (ürün 28g toplamı bir hattan, günlük şekil başka hattan): Bias ve WAPE_28g seviye hattıyla birebir aynı kalır, yalnız WEEK/MAE değişir. L2 seviyesi x L1 şekli: WEEK 21.4/20.6/22.2 (summer 22.24 > 22, kısıt YOK); L2 seviyesi x L3 şekli: 20.5/17.5/23.5 (summer YOK); L2 seviyesi x L2 şekli = L2. Diğer seviye hatları (L1, L3) q4 Bias'tan elenir. Şekil değişimi W28'i hiç iyileştirmez.

## LOFO (her kat dışarıda: ağırlık/λ seç -> dışarıdaki katı ölç; 6 kat ortalaması)
| Yöntem | Bias | WAPE_28g | WEEK_STORE | MAE |
|---|---|---|---|---|
| L2 λ=1.25 sabit (harmansız) | 0.971 | **38.38** | **19.54** | 59.30 |
| λ'yı LOFO ile seç (yalnız L2) | 0.960 | 38.82 | 20.58 | 59.01 |
| ağırlık seç (λ=1.25) | 0.955 | 39.44 | 20.76 | 58.99 |
| ağırlık + λ seç | 0.953 | 39.52 | 20.94 | 58.94 |
Harman LOFO'da L2 saf'tan KÖTÜ: Q4 2010 ilk katı (fold 0) dışarıdayken kısıt ihlali (düşük Bias) yüzünden L3 ağırlığı 0.6'ya çıkıyor ve fold 0'da W28 43.6 -> 51.1 oluyor (Bias 0.74 -> 0.68). Harmanın 0.45 puanlık dev kazancı örnek-içi ve kararsız.

## λ duyarlılığı (L2 bileşenleri baz + λ*toptan, `l2_components.parquet`; aynı dev katları)
| λ | Bias (t/q4/su) | WAPE_28g (t/q4/su) | WEEK (t/q4/su) | MAE | kısıt |
|---|---|---|---|---|---|
| 1.00 | 0.893/0.836/0.951 | 37.76/40.01/35.50 | 20.65/21.82/19.48 | 56.85 | q4 Bias YOK |
| 1.10 | 0.924/0.866/0.983 | 37.82/39.80/35.85 | 19.81/20.35/19.27 | 57.82 | q4 Bias YOK |
| 1.25 | 0.971/0.912/1.030 | 38.38/40.02/36.74 | 19.54/18.87/20.21 | 59.30 | OK |
Seçilen harman (0/0.9/0.1) için: λ=1.0 ve 1.1'de hiçbir ağırlık kombinasyonu kısıtları sağlamıyor (fizibil küme boş; `lam_grid.csv`); yalnızca λ=1.25'te fizibil. Yani λ=1.25 q4 Bias>=0.90 kısıtının ZORUNLU koşulu (L2 yaz Bias'ı λ=1.25'te 1.03, fold 3 = 1.25 aşırı tahmin). λ, dev'de q4 Bias'ı (0.836 -> 0.912) için seçildi; bu Q4 2010'un güçlü artışına ayarlıdır. L2 SONUC.md'deki uyarı geçerli: test Q4 2011 için λ=1.25 aşırı tahmin riski taşır (λ=1.0-1.1 daha güvenli ama dev'de q4 Bias 0.84-0.87; WAPE_28g 37.8 ile bir tık daha iyi).

## Seçim
Seçilen: **L2 tek başına, λ=1.25 (w1=0, w2=1, w3=0)**. Gerekçe: kısıtları sağlayan en iyi harman yalnız 0.45 puan (<0.5) daha iyi WAPE_28g veriyor, LOFO'da harman kötüleşiyor, ek serbest parametre (L3 ağırlığı) ve ek bağımlılık getiriyor. Şekil/seviye karışımı W28'i değiştirmiyor. `model.py` WEIGHTS sözlüğüyle genel harmanı destekler (L2 dışı ağırlıklar 0).

goal_check (dev; task hedefleri): Bias 0.90-1.10 OK (q4 0.912, summer 1.030); WEEK<=22 OK (19.5 / 18.9 / 20.2); **WAPE_28g<=30 YOK (38.4; q4 40.0; summer 36.7)**. Harness'in kendi hedefleri (WEEK<=15, MAE<=44) de tutmaz. Neden: L2 teşhisi — toptan (>=200 adet kalem) tahmin edilemezliği; kusursuz baz ile bile 29.1. Üç hat farklı hata taşısa da ortak bu tavan nedeniyle harman WAPE_28g'yi 37.6'nın altına indirmiyor.

## Uçtan uca doğrulama
`run_dev.py`: `evaluate_v2(daily, combo.model.predict, "dev")` -> Bias 0.971 (q4 0.912, su 1.030), WAPE_28g 38.38 (40.02/36.74), WEEK 19.54 (18.87/20.21), MAE 59.30: önbellek sonucuyla özdeş (fark 0; L2 disk önbelleği kullanıldı). `dev_preds.parquet` = bu çıktı.
