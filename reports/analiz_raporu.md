# Analiz raporu: segmentler, artık dağılımı, açıklanabilirlik

Dal: `yeniden-kurulum` · Üretim: `python -m src.analysis` · Ana rapor: [model_raporu.md](model_raporu.md) · Sütun tanımları: [../docs/veri_sozlugu.md](../docs/veri_sozlugu.md).
Sayılar `results/segment_metrics.csv`, `results/residual_normality.csv`, `results/shap_importance.csv` dosyalarından alınmıştır.

## 1. Segment analizi

**Yöntem.** Test dönemi (17 origin, 100 ürün, 4 ufuk) hataları ürün segmentlerine göre ayrıldı. Segmentler: talep sınıfı (`demand_class`: 70 erratic, 30 smooth;
bu üründe aralıklı/lumpy ürün yoktur), hacim terciliği (`total_qty`; kesimler 10,900 ve 17,535 adet) ve toptan payı terciliği (`bulk_share`; kesimler 0.099 ve 0.175).
Tercil gruplarında 34/33/33 ürün vardır. Karşılaştırılan yöntemler: `lgbm_ens`, `mmed_8`, `croston_sba`, `ma_8`. Kalın değer satırın en iyisidir.
Tercil kesimleri tüm dönem toplamlarından hesaplandığı için yalnızca açıklayıcıdır, model girdisi değildir.

![Segment hataları](figures/segment_hata.png)

**Haftalık WAPE (düşük iyi)**

| Segment | Ürün | lgbm_ens | mmed_8 | croston_sba | ma_8 |
|---|---:|---:|---:|---:|---:|
| Talep sınıfı: erratic | 70 | **58.32** | 59.70 | 60.90 | 63.16 |
| Talep sınıfı: smooth | 30 | 42.14 | 40.98 | **40.56** | 41.45 |
| Hacim: düşük | 34 | **60.49** | 62.45 | 68.70 | 68.91 |
| Hacim: orta | 33 | **56.68** | 58.31 | 57.46 | 59.68 |
| Hacim: yüksek | 33 | 49.52 | **49.23** | 49.33 | 51.29 |
| Toptan payı: düşük | 34 | 42.08 | 42.50 | **41.93** | 42.06 |
| Toptan payı: orta | 33 | **50.12** | 52.08 | 52.01 | 51.61 |
| Toptan payı: yüksek | 33 | 62.85 | **62.10** | 64.26 | 69.26 |

**4 haftalık toplam WAPE (WAPE_4w)**

| Segment | Ürün | lgbm_ens | mmed_8 | croston_sba | ma_8 |
|---|---:|---:|---:|---:|---:|
| Talep sınıfı: erratic | 70 | **42.60** | 48.40 | 45.79 | 47.37 |
| Talep sınıfı: smooth | 30 | 28.20 | 28.95 | 26.90 | **26.80** |
| Hacim: düşük | 34 | **46.48** | 53.51 | 56.45 | 56.73 |
| Hacim: orta | 33 | **40.90** | 46.64 | 41.58 | 43.42 |
| Hacim: yüksek | 33 | **34.44** | 37.17 | 34.74 | 35.55 |
| Toptan payı: düşük | 34 | **28.58** | 30.71 | 28.62 | 28.72 |
| Toptan payı: orta | 33 | **34.10** | 39.98 | 38.61 | 36.07 |
| Toptan payı: yüksek | 33 | **47.44** | 51.22 | 47.61 | 52.55 |

**Bias (Σtahmin/Σgerçek; 1 yansız) ve MASE**

| Segment | Bias lgbm_ens | Bias mmed_8 | Bias croston_sba | Bias ma_8 | MASE lgbm_ens | MASE mmed_8 | MASE croston_sba | MASE ma_8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Talep sınıfı: erratic | 0.82 | 0.67 | 0.81 | 0.88 | 0.93 | 0.97 | 1.00 | 1.01 |
| Talep sınıfı: smooth | 0.95 | 0.85 | 0.88 | 0.94 | 0.78 | 0.77 | 0.76 | 0.77 |
| Hacim: düşük | 0.76 | 0.55 | 0.73 | 0.80 | 0.92 | 0.97 | 1.04 | 1.02 |
| Hacim: orta | 0.83 | 0.72 | 0.80 | 0.88 | 0.95 | 0.99 | 0.97 | 1.00 |
| Hacim: yüksek | 0.90 | 0.77 | 0.87 | 0.93 | 0.77 | 0.77 | 0.78 | 0.79 |
| Toptan payı: düşük | 0.94 | 0.86 | 0.87 | 0.93 | 0.76 | 0.78 | 0.78 | 0.77 |
| Toptan payı: orta | 0.91 | 0.78 | 0.84 | 0.91 | 0.99 | 1.05 | 1.05 | 1.02 |
| Toptan payı: yüksek | 0.76 | 0.59 | 0.80 | 0.87 | 0.91 | 0.90 | 0.96 | 1.03 |

**Çıkarımlar**

- Hata, talebin düzensizliğiyle birlikte artar: smooth ürünlerde WAPE yaklaşık 41-42, erratic ürünlerde 58-63. Toptan payı yükseldikçe `lgbm_ens` WAPE'si 42.1 -> 50.1 -> 62.9'a çıkar;
  toptan sipariş gürültüsü model seçiminden bağımsız bir hata tabanıdır.
- `lgbm_ens`in kazancı zor segmentlerde toplanır: erratic ürünlerde `mmed_8`e göre haftalık WAPE 1.4, WAPE_4w 5.8 puan daha iyi; düşük hacimli üçte birde WAPE_4w 46.5 (`mmed_8` 53.5, `ma_8` 56.7).
- Smooth ürünlerde model üstünlük sağlamıyor: haftalık WAPE'de `croston_sba` (40.56) ve `mmed_8` (40.98) modelden (42.14) iyi; WAPE_4w'de `ma_8` ve `croston_sba` önde. Düzenli ürünlerde basit ortalama yeterli.
- Haftalık WAPE'deki üstünlük segment bazında küçük (çoğunlukla 1-2 puan) ve segmentler arası tutarsızdır (yüksek hacim ve yüksek toptan payında `mmed_8` önde). Fark, ana raporda anlamlı bulunmayan genel farkla uyumludur.
- Tüm yöntemler eksik tahmin yapar (Bias < 1). `lgbm_ens` en yansız olandır (0.76-0.95), `mmed_8` en yanlı olandır (0.55 düşük hacimde). Medyan temelli yöntem WAPE'de iyi görünse de stokta kıtlık riskini artırır.
- Yüksek toptan paylı ürünlerde `lgbm_ens` Bias'ı da 0.76'ya düşer: büyük tek seferlik siparişler tahmin edilemediği için toplam talep eksik kalır.

## 2. Artık dağılımı ve normallik

**Neden.** Güvenlik stoku formülü (z · σ) artıkların yaklaşık normal olduğunu varsayar. Bunu, seçim yapılan doğrulama döneminde (29 origin) `lgbm_ens` için h=1 ölçekli artıklar
`(y − pred) / scale` üzerinde sınadık (n = 2,900; ürün başına 29 gözlem). `scale` ürünün MASE ölçeğidir; böylece farklı hacimli ürünler karşılaştırılabilir olur.

![Artık dağılımı ve QQ grafiği](figures/artik_dagilimi.png)

| Ölçüt | Değer |
|---|---:|
| Ortalama / medyan | 0.26 / −0.02 |
| Standart sapma | 1.35 |
| Çarpıklık | 3.72 |
| Fazla basıklık (normal = 0) | 26.64 |
| Shapiro-Wilk (500 rastgele örnek, tohum 42) | W = 0.769, p = 6.4e-26 |
| D'Agostino K² (tüm 2,900 artık) | K² = 2,411, p < 1e-300 (sayısal sıfır) |
| Ürün başına Shapiro: %5'te reddeden ürün payı | %73 (100 üründen 73) |
| Ürün başına Shapiro: medyan p | 0.0016 |
| Gözlenen 95. yüzdelik (ort. üzerinde, std cinsinden) | 1.60 (normalde 1.645) |
| Gözlenen 99. yüzdelik (ort. üzerinde, std cinsinden) | 3.93 (normalde 2.33) |
| Gözlenen 5. yüzdelik (ort. altında, std cinsinden) | −0.99 (normalde −1.645) |
| \|z\| > 3 payı | %1.86 (normalde %0.27) |

**Çıkarımlar**

- Normallik güçlü biçimde reddedilir: her iki genel testte ve ürünlerin %73'ünde (p < 0.05). Dağılım sağa çarpık (3.72) ve çok ağır kuyrukludur (fazla basıklık 26.6); merkez dar, sağ kuyruk uzundur.
- Ağır kuyruk toptan siparişlerden gelir: model bu patlamaları öngöremez, artık çok büyük pozitif değerler alır (QQ grafiğinde en uç nokta yaklaşık 19 ölçek birimi).
  Ortalama artık pozitiftir (0.26), medyan sıfıra yakındır: tipik hafta için tahmin dengeli, ancak toplamda eksik tahmin eden uzun bir kuyruk vardır.
- Standart sapma kuyruktan şişer. %95 hizmet düzeyinde normal varsayım şans eseri uyumludur (gözlenen 1.60 std, formül 1.645 std), fakat %99'da gerçek kantil 3.93 std iken formül 2.33 std verir:
  yüksek hizmet düzeylerinde normal formülü stoku **ciddi biçimde eksik** bırakır. Alt kuyruk ise kısadır (−0.99 std), yani sol tarafta normal formül fazla temkinli olur.
- **Güvenlik stoku için sonuç:** normal varsayımlı SS (z · σ · √L) güvenilir değildir. Ürün bazında ampirik veya kantil regresyonla (ör. LightGBM `objective="quantile"`) hedef hizmet düzeyinin
  doğrudan kantili kullanılmalıdır; 95%'in üstündeki hizmet düzeylerinde fark büyür. Normal tabanlı SS en fazla bir referans çizgisi olarak tutulmalıdır.
- Sınırlama: ürün başına yalnızca 29 gözlem vardır (komşu origin'ler ilişkili olabilir), ürün düzeyi testler düşük güçlüdür; toplu sonuç (n = 2,900) ise çok net.

## 3. Model açıklanabilirliği (SHAP)

**Yöntem.** `FINAL_CONFIG`'teki LightGBM bileşeni (ölçekli L1 hedef, `num_leaves=7`, 250 ağaç, ürün kimliği kategorik) tek tohumla, son test origin'ine (2011-10-31) kadarki tüm veriyle,
`src/models/gbm.py` ve `src/features/weekly.py` fonksiyonlarıyla eğitildi. SHAP, eğitim çerçevesinden rastgele 5,000 satırlık örnekte `shap` 0.54.1 `TreeExplainer` ile hesaplandı
(`shap` kurulumu ve içe aktarımı bu ortamda başarılı oldu, LightGBM `pred_contrib` yedeği gerekmedi). Değerler **ölçekli hedef (y/s)** uzayındadır: 0.1'lik SHAP, tahminin ürün ölçeğinin %10'u kadar kaydığı anlamına gelir.
Topluluktaki `mmed_8` ve `seasonal_ma_8` ağırlıkları (0.4) kapsam dışıdır; yalnızca LightGBM bileşeni (ağırlık 0.6) açıklanır, 5 tohumun yalnızca biri kullanılmıştır.

![SHAP özeti](figures/shap_ozet.png)

**En önemli 10 öznitelik (ortalama |SHAP|)**

| # | Öznitelik | Açıklama | Ort. \|SHAP\| | Pay |
|---:|---|---|---:|---:|
| 1 | `item_id` | Ürün kimliği | 0.125 | %19.1 |
| 2 | `ya_mean3` | Geçen yıl aynı dönemin 3 haftalık ort. talebi | 0.078 | %11.9 |
| 3 | `median_4` | 4 haftalık medyan talep | 0.051 | %7.8 |
| 4 | `ewm_03` | Üstel ağırlıklı ortalama (alfa 0.3) | 0.050 | %7.7 |
| 5 | `orders_mean_4` | 4 haftalık ort. sipariş sayısı | 0.043 | %6.6 |
| 6 | `woy` | Yılın haftası | 0.035 | %5.4 |
| 7 | `lag_1` | Çapa haftası talebi | 0.028 | %4.2 |
| 8 | `median_8` | 8 haftalık medyan talep | 0.027 | %4.2 |
| 9 | `store_mean_13` | Mağaza 13 haftalık ort. hacmi | 0.026 | %4.0 |
| 10 | `item_share_13` | Ürünün mağaza hacmi payı (13 hf.) | 0.020 | %3.1 |

**Öznitelik grubuna göre pay** (toplam |SHAP| içindeki oran)

| Grup | Pay | Grup | Pay |
|---|---:|---|---:|
| Ürün kimliği | %19.1 | Üstel ort. (`ewm`) | %8.5 |
| Kayan istatistikler (`roll`) | %17.9 | Takvim | %7.6 |
| Geçen yıl (`yearago`) | %16.4 | Gecikmeler (`lags`) | %4.7 |
| Sipariş/müşteri (`orders`) | %12.3 | Trend, sıfır payı, fiyat, ölçek, ufuk | %5.2 |
| Mağaza (`store`) | %8.5 | | |

**Çıkarımlar**

- En büyük tek etki ürün kimliğidir (%19). Hedef ürün ölçeğine bölündüğü için kimlik, ürünün ölçek dışı kalıcı özelliklerini (ör. ürüne özgü göreli düzey ve toptan eğilimi) taşır; 100 ürünlü global modelde ürün başına sabit düzeltme işlevi görür.
- Mevsimsel bellek ikinci sırada: `ya_mean3` (%11.9) ve `ya_qty` ile yılın haftası (`woy`, %5.4) birlikte geçen yılın örüntüsünün hedef için bilgi taşıdığını gösterir. Yalnızca iki yıllık veri olduğundan bu etki, tek yıllık gözleme dayanır
  ve aşırı öğrenme riski taşır.
- Kısa vadeli seviye öznitelikleri (`median_4`, `ewm_03`, `lag_1`, `median_8`) birlikte yaklaşık %24 pay alır; medyan ve üstel ortalamalar tek haftalık patlamalara dayanıklı oldukları için ham gecikmelerden (`lag_1`, %4.2) daha etkilidir. Bu, toptan gürültüsünün modelce sönümlendiğini gösterir.
- Sipariş sayısı (`orders_mean_4`, %6.6) ve müşteri sayısı (`cust_mean_4`, %3.1) talebin tek bir büyük siparişten mi yoksa geniş tabandan mı geldiğini ayırt eder: yüksek sipariş sayısı daha yüksek tahmini, çok büyük adet/sipariş (`units_per_order_13`) ise yukarı kaydırır (şekilde sağa dağılan kırmızı noktalar).
- Mağaza hacmi belirtileri (`store_mean_13`, `item_share_13`) ters yönde çalışır: mağaza geneli yüksekken (`store_mean_13`) ve ürünün mağaza payı düşükken (`item_share_13`) ürün tahmini sırasıyla aşağı ve yukarı kayar (ortalamaya dönüş benzeri bir etki). Yorumlanması dikkat ister; nedensel okunmamalıdır.
- Fiyat, sıfır payı ve trend öznitelikleri toplamda %5 civarındadır; ufuk (`h`) ve ölçek (`log_scale`) ihmal edilebilir. SHAP katkısı nedensel değil, modelin kullandığı ilişkiyi gösterir; ilişkili öznitelikler (ör. `median_4` ve `ewm_03`) payı paylaşır, tek tek sıralamalar kayabilir.
