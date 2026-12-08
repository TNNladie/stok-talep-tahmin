# R3-hybrid: seviye L2'den, ürün dağılımı ensemble_total'dan (yalnız dev, 6 kat; test ÇALIŞTIRILMADI)

Yöntem: S = L2 mağaza 28g toplamı (Σ_k L2_k); ürün toplamı T_k = S·p_k; günlere dağıtım L2 veya ensemble_total günlük şekliyle. Metrikler `harness_v2._fold_metrics/_agg`. L2 ve ensemble_total dev değerleri birebir yeniden üretildi (L2 38.38/19.54/Bias 0.971; ET 40.96/33.56/0.678). Betikler: `cache_ref.py` (ET, MA28 önbellek), `variants.py` (ızgara -> `variants.csv`, `variants_folds.csv`, `lofo.csv`), `run_dev.py`.

## Varyantlar (tüm / q4 / summer). Bias tüm varyantlarda L2 ile aynı (0.971/0.912/1.030; S sabit). Şekil = L2 günlük şekli.
| Varyant | WAPE_28g (t/q4/su) | WEEK_STORE (t/q4/su) | MAE | kısıt |
|---|---|---|---|---|
| L2 saf | 38.38/40.02/36.74 | 19.54/18.87/20.21 | 59.30 | OK |
| H1 (p=ET payı) | 41.37/43.18/39.56 | 19.46/18.85/20.08 | 58.51 | OK |
| H2 a=0.25 | 38.24/39.91/36.56 | 19.52/18.87/20.18 | 58.95 | OK |
| H2 a=0.50 | 38.80/40.39/37.20 | 19.50/18.86/20.15 | 58.71 | OK |
| H2 a=0.75 | 39.85/41.49/38.20 | 19.48/18.85/20.11 | 58.56 | OK |
| H3 geo a=0.25 | 38.39/40.03/36.74 | 19.51/18.86/20.16 | 58.89 | OK |
| H3 geo a=0.50 | 39.01/40.58/37.44 | 19.49/18.86/20.13 | 58.65 | OK |
| H3 geo a=0.75 | 40.12/41.79/38.44 | 19.48/18.85/20.11 | 58.52 | OK |
| H3 aritm. a=0.25 (en iyi) | **38.16**/39.80/36.52 | 19.53/18.87/20.19 | 59.03 | OK |
| H3 aritm. a=0.50 | 38.53/40.13/36.92 | 19.51/18.86/20.16 | 58.79 | OK |
| H3 aritm. a=0.75 | 39.46/41.07/37.85 | 19.49/18.85/20.13 | 58.60 | OK |
| H4 MA28 payı a=0.5 / 1.0 | 39.60 / 43.78 | 19.56 / 19.57 | 59.65 / 60.44 | OK |
| H4 L3 payı a=0.5 / 1.0 | 39.15 / 42.03 | 19.51 / 19.48 | 58.99 / 59.05 | OK |
| ensemble_total saf (ref.) | 40.96/43.93/37.99 | 33.56/35.19/31.94 | 52.18 | YOK (Bias 0.68) |
ET günlük şekli kullanılırsa (shapeet) WEEK summer 22.7-23.4 > 22 -> tüm shapeet varyantları kısıttan elenir (WAPE_28g aynı kalır, çünkü yalnız şekil değişir). Tüm sayılar `variants.csv`.

## Bulgular
- Ürün payı ET'den alındığında WAPE_28g KÖTÜLEŞİYOR (H1 41.4 vs L2 38.4): ET'nin ürün dağılımı, en azından seviye düzeltildikten sonra, L2'nin kendi dağılımından iyi değil (dev'de). ET'nin 41.0'lık skoru seviye hatasıyla birlikte; L2 dağılımı zaten daha iyi. Test'teki L2'nin ürün-düzeyi kötülüğü dev'de görünmüyor (dev'de L2 < ET); sebep dev/test rejim farkı olabilir, dev'den çıkarılamaz.
- Kısıtlı en iyi: H3 aritmetik a=0.25, 38.16 -> L2'ye göre -0.22 puan (<0.5). Fark eşik altı; kat bazında H3 aritm. 0.25 - L2 W28 farkı: +0.60/-0.68/-0.57/-0.72/0.00/+0.07 (tutarsız işaret).
- WEEK_STORE hemen hiç değişmiyor (±0.06): mağaza toplamı ve günlük şekil L2'de sabit.

## LOFO (kat dışarıda: kalan 5 katta kısıt+min W28 ile varyant seç, dışarıdaki katta ölç; fark<0.5 ise L2)
Her 6 katta seçilen = L2 saf (hiçbir varyant 5 kat içinde 0.5 puan kazanç vermedi). LOFO: W28 38.38, Bias 0.971, WEEK 19.54 = L2 ile özdeş. Kat bazında L2 W28: 43.6/46.6/29.9/39.9/40.6/29.8.

## Seçim
**L2 saf (alpha=0)**. Hibritlerin en iyisi (H3 aritm. 0.25) yalnız 0.22 puan kazandırıyor (<0.5) ve LOFO'da seçilmiyor; ürün payını ensemble_total'dan almak WAPE_28g'yi kötüleştiriyor. `model.py` alpha>0 (H2) desteği içerir ama varsayılan 0.

## Uçtan uca
`run_dev.py`: evaluate_v2(model.predict, "dev") -> Bias 0.971 (q4 0.912, su 1.030), WAPE_28g 38.38 (40.02/36.74), WEEK 19.54 (18.87/20.21), MAE 59.30; önbellek sonuçlarıyla özdeş. `dev_preds.parquet` bu çıktıdır.
