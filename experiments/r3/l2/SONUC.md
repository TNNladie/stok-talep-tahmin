# R3-L2: Baz + Toptan ayrıştırması (ortalama-yansız toplam çıktı)

Yalnızca `split="dev"` (6 kat: 3x Q4 2010 + 3x yaz 2011). `test` ÇALIŞTIRILMADI. Keşifte tek tohum; seçilen varyant 3 tohum. 2 çekirdek, n_jobs=1.
Tüm denemeler `explore_log.jsonl`'de; seçilen varyantın bileşen teşhisi `component_diag.csv`, `final_dev.json`.

## Seçilen varyant (`model.py: SELECTED`)
- **Baz**: kalem < 200 adet (sabit eşik). LightGBM, **Poisson**, kırpmasız hedef, zaman ağırlığı yarı ömür 90 gün, 3 tohum.
  Düzenlileştirilmiş: num_leaves=15, min_child_samples=100, n_estimators=600, lr=0.03, colsample=0.5, reg_lambda=10.
  Öznitelikler: add_features+extra (hedef = baz seri) + mağaza sezon öznitelikleri (st_l28, st_l91, geçen yıl mağaza baz sezon indeksi 14/28 gün `st_sea14/28`, mağaza YoY `st_yoy`, `st_exp`, ürünün mağaza içi payı 28/91 gün, `item_exp`; hepsi shift>=28, geçen yıl >=350, yoksa NaN).
  Son adım: 0.5 x LightGBM + 0.5 x son 28 açık günün baz ortalaması (kapalı gün 0).
- **Toptan**: ürün bazında son 60 AÇIK günün toptan (>=200) hacmi / 60, %30 mağaza ortalamasına büzülmüş, x is_open. (Sezon çarpanı ve LightGBM toptan denendi, seçilmedi.)
- **Toplam** = baz + 1.25 x toptan. Kalibrasyon KAPALI (k=0).
- API: `predict(df,cut,horizon)`, `predict_base(...)`, `predict_bulk(...)` (beklenen toptan, lambda uygulanmamış: predict = predict_base + lam*predict_bulk). Hepsi DataFrame[item_id,date,pred].

## Sonuçlar (dev, evaluate_v2)
| Model | Küme | MAE | Bias | WAPE_28g | WEEK_STORE |
|---|---|---|---|---|---|
| **L2 seçilen** | tüm | 59.30 | **0.971** | 38.4 | **19.5** |
| | q4 | 73.00 | **0.912** | 40.0 | 18.9 |
| | summer | 45.60 | **1.030** | 36.7 | 20.2 |
| ensemble_total (ref) | tüm / q4 / summer | 52.18 / 65.57 / 38.78 | 0.678 / 0.662 / 0.695 | 41.0 / 43.9 / 38.0 | 33.6 / 35.2 / 31.9 |
| ma28 (ref) | tüm / q4 / summer | 59.90 / 74.10 / 45.71 | 0.939 / 0.900 / 0.978 | 43.2 / 43.1 / 43.2 | 21.3 / 20.1 / 22.5 |
| ensemble (ref) | tüm | 49.15 | 0.409 | 59.8 | 59.1 |

Kat bazında Bias: [0.744, 0.926, 1.065, 1.246, 0.879, 0.964]; WAPE_28g: [43.6, 46.6, 29.9, 39.9, 40.6, 29.8]; WEEK: [25.6, 24.5, 6.5, 27.9, 17.1, 15.6].

### goal_check (harness_v2 çıktısı; harness'te WEEK<=15, MAE<=44)
- tüm: Bias=0.971 (0.9-1.1) OK | WAPE_28g=38.376 (<=30) YOK | WEEK_STORE_WAPE=19.539 (<=15) YOK | MAE=59.299 (<=44) YOK
- q4: Bias=0.912 OK | WAPE_28g=40.017 YOK | WEEK=18.872 YOK(15) | MAE=73.003 YOK
- summer: Bias=1.03 OK | WAPE_28g=36.735 YOK | WEEK=20.207 YOK(15) | MAE=45.596 YOK
Görev hedefleriyle (WEEK<=22): **Bias (q4 ve summer) OK, WEEK_STORE<=22 OK (tüm, q4, summer), WAPE_28g<=30 TUTMADI (38.4).** MAE bir hedef değil (toplam çıktı; rapor: 59.3, ma28 ile aynı düzey).

## Bileşen teşhisi (dev ortalaması; baz/toptan gerçeği kalem bölünmesinden; bulk payı katlarda %29-50)
| Bileşen | Bias | WAPE_28g | WEEK |
|---|---|---|---|
| Baz (tek başına, baz gerçeğine karşı) | 0.906 (q4 0.88, su 0.93) | 29.9 | 19.6 |
| Toptan (1.25x beklenen, toptan gerçeğine karşı) | 1.17 | 85 | 50 |
| Toplam | 0.971 | 38.4 | 19.5 |
| Taban: ORAKEL baz + tahmin toptan | 1.04 | **29.1** | 16.7 |
| Taban: tahmin baz + ORAKEL toptan | 0.93 | 19.3 | 12.8 |
**WAPE_28g<=30 hedefi toptanın tahmin edilemezliği yüzünden ulaşılamaz:** baz KUSURSUZ bilinse bile bu toptan tahmini WAPE_28g'yi ancak 29.1'e indirir; gerçek bazla (hata 29.9) 38'e çıkar. Toptan (kalem >=200) günlük/ürün düzeyinde zamanı rastgele; beklenen değer toplamda yansız ama ürün-28 gün düzeyinde hata büyük.

## Deney özeti (dev, toplam çıktı; tam liste explore_log.jsonl)
- Ağır ve düzenlenmemiş LightGBM (config: 127 yaprak, min_child 10, 1000 ağaç) baz hedefinde bile **Bias 0.70-0.77** verdi (eğitimde 1.0, test'te düşük = aşırı uyum; tweedie/poisson, ofset init_score, öznitelik grubu çıkarma fark etmedi). Asıl düzeltme **düzenlileştirme** (yaprak 15, min_child 100, ağaç 300-600): baz Bias 0.70 -> 0.87-0.95; en az öznitelikli model bile 1.04 veriyor. Bu, mevcut Bias 0.41-0.68'in ana nedenlerinden biri.
- Poisson ~ Tweedie 1.1-1.2 (Tweedie biraz daha düşük Bias); kırpma 0.999 etkisiz (baz zaten <200); yarı ömür 90/180/365 küçük fark (90 hafif iyi); n_estimators 600 > 300; 3 tohum ~ 1 tohum (fark gürültü).
- Mağaza sezon öznitelikleri: WEEK 21.5 -> 20.7 (tek tohum, aynı toptan), Bias aynı; q4'te fark yok (geçmiş yıl yok), yazda küçük kazanç. Kazanç küçük, yön tutarlı.
- Baz eşiği p95 (ürün bazında): total Bias +0.015, W28 +0.6, WEEK +1.1 (daha kötü); sabit 200 seçildi.
- Ortalama harmanı: LightGBM'in %50'si son 28 açık gün ortalamasıyla: W28 40.3 -> 39.2, WEEK ~+0.7 (W91 toptan). LightGBM tek başına ma91'e göre ancak biraz iyi (W28 40.3 vs 42.3, WEEK 21 vs 23.5).
- Toptan penceresi: 28/45/60/91/182 açık gün için W28 = 40.0/37.8/37.9/39.2/41.5; kısa pencere daha iyi (Q4'te toptan yükseliyor). Büzme 0.3 en iyi (0: 39.8, 0.6: 40.6, 1.0: 45.7). Sezon çarpanı (geçen yıl) yararsız (WEEK +0.4-0.7). Toptan LightGBM (Poisson) kötü: Bias 0.82, WEEK 26.5.
- lambda: 1.0/1.1/1.2/1.25/1.3 -> Bias 0.893/0.924/0.955/0.971/0.986; q4 0.836/0.866/0.896/0.912/0.927; summer 0.951/0.983/1.014/1.030/1.046; WEEK 20.6/19.8/19.4/19.5/19.8. lambda=1.25 q4>=0.90'ı sağlayan en küçük değere yakın seçildi (1.2'de q4 0.896).
- **Kalibrasyon (isteğe bağlı, kapalı bırakıldı):** son k=1-3 kesimin baz gerçek/tahmin oranı: k=1 fold 1'i 0.80->1.12 yapıyor ama fold 2/5'i bozuyor (q4 W28 +5); k=3,a=0.5: Bias ~aynı, W28 38.0 (kalibrasyonsuz 37.9), WEEK 21.1 vs 21.1. Fayda yok, gecikmeli sinyal.

## Gözlem: Q4 2010 katlarında eğitim geçmişi kısa
Fold 0 (kesim 2010-09-17, 9.5 ay geçmiş): Bias 0.744 (baz 0.64): Q4 sıçraması hiç görülmemiş, geçen yıl öznitelikleri NaN, hiçbir geçmişten öğrenilebilir sinyal yok; 0.9 için gereken ~%40'lık artış ölçülemez. Q4 Bias'ı 0.912 olan bu sonuç fold 1-2'nin (0.93, 1.07) fold 0'ı telafi etmesine dayanıyor ve lambda=1.25 ile elde edildi; yani q4 "dev" hedefi kısmen lambda ayarıyla ulaşıldı. Yaz katlarında ise Bias [1.25, 0.88, 0.96]: fold 3 (haziran sonu) %25 fazla (toptan tahmininin yüksek olduğu dönem, bulk_exp/gerçek 1.74). Kat başına Bias yayılımı ±0.2, yani Bias 0.9-1.1 bandı ortalamada tutuyor ama tek kesimde tutmayabilir. Test Q4 2011 için lambda=1.25'in aşırı tahmin riski var (YoY 0.8, 2011 Q4 yükselişi zayıf); orkestratör bunu lambda=1.0-1.1 ile (Bias 0.89-0.92) karşılaştırabilir.

## Sızıntı testi (`leak_test.py`, `leak_test.log`) — GEÇTİ
Kesimler 2010-11-12 ve 2011-08-19; önbellek kapalı, model baştan eğitildi. (a) df'de kesim sonrası qty/price rastgele çöp, (b) lines.parquet'te kesim sonrası kalemler x7+gürültü ve 500 uydurma 5000 adetlik kalem, (c) ikisi birden: total/base/bulk çıktılarında **max|fark| = 0**. Kontrol: kesim öncesi son 20 günün qty'si x1.5 -> fark 565 / 163 (test duyarlı). Ek: `lines_upto` her çağrıda `assert date<=cut`; eşik (sabit 200 / p95) yalnızca date<=cut kalemlerinden; kalibrasyon yalnızca (cut-28j, cut-28j+28] pencerelerini kullanır (assert).

## Dosyalar
`model.py`, `dev_preds.parquet` (item_id,date,qty,pred,fold; 8400 satır, seçilen varyant), `final.py`/`final_dev.json`/`component_diag.csv`, `leak_test.py/.log`, `explore_log.jsonl`, `x*.py` (deney betikleri), `bt.py` (baz tek başına skor), `cache/` (disk önbelleği, silinebilir).
