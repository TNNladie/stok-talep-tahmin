# Veri sözlüğü

UCI Online Retail II verisinden üretilen tabloların sütun tanımları. Örnek değerler ve sayılar gerçek dosyalardan alınmıştır.
Üretim: `python -m src.data.clean` (kurallar `src/data/clean.py`). Para birimi GBP; zaman damgaları saat dilimsizdir.

## 1. Ham veri (`data/raw/online_retail_II.parquet`)

1,067,371 satır, 2009-12-01 - 2011-12-09, iki sayfa (`sheet` sütunu: `Year 2009-2010`, `Year 2010-2011`). Her satır bir fatura kalemidir.

| Sütun | Tür | Birim | Örnek | Not |
|---|---|---|---|---|
| `Invoice` | string | - | `489434`, `C489449` | 6 haneli fatura no. `C` öneki iptal faturası; `A` öneki borç düzeltmesi (6 satır). |
| `StockCode` | string | - | `85048`, `79323P` | Ürün kodu; harf ekleri olabilir. Ürün olmayan kodlar da içerir (`POST`, `M`, `BANK CHARGES`...). |
| `Description` | string | - | `15CM CHRISTMAS GLASS BALL 20 LIGHTS` | Serbest metin; boş olabilir. |
| `Quantity` | int64 | adet | `12` | Aralık -80,995 ... 80,995. Negatif: iptal/düzeltme. |
| `InvoiceDate` | datetime | tarih-saat | `2009-12-01 07:45:00` | Fatura zamanı. |
| `Price` | float64 | GBP / adet | `6.95` | Birim fiyat; 0 veya negatif olabilir (düzeltme). |
| `Customer ID` | Int64 | - | `13085` | Boş (NA) oran %22.8. |
| `Country` | string | - | `United Kingdom` | 43 farklı ülke. |

## 2. Etiketli kalemler (`data/interim/lines.parquet`)

Ham satır sayısı kadar satır (1,067,371); ham sırayla aynı. Ham sütunlar standartlaştırılır ve etiketler eklenir.

| Sütun | Tür | Birim | Örnek | Not |
|---|---|---|---|---|
| `invoice` | string | - | `489434` | `Invoice` metin olarak. |
| `item_id` | string | - | `79323P` | `StockCode`; boşluklar kırpılmış, büyük harfe çevrilmiş. |
| `description` | string | - | `PINK CHERRY LIGHTS` | Boş değerler `""`, kırpılmış. |
| `qty` | int64 | adet | `12` | `Quantity`. |
| `price` | float64 | GBP / adet | `6.75` | `Price`. |
| `ts` | datetime | tarih-saat | `2009-12-01 07:45:00` | `InvoiceDate`. |
| `date` | datetime | gün | `2009-12-01` | `ts` gün başlangıcına yuvarlanmış. |
| `customer_id` | float64 (NA'lı) | - | `13085.0` | Müşterisizse NaN. |
| `country` | string | - | `United Kingdom` | |
| `line_type` | string | - | `sale` | Aşağıdaki 5 değerden biri; birbirini dışlar. |
| `cancelled` | bool | - | `False` | İptal faturasıyla eşleşen satış. |
| `is_valid_sale` | bool | - | `True` | İptal edilmemiş satış. |
| `is_bulk` | bool | - | `False` | Toptan kalem (yalnızca analiz). |
| `customer_known` | bool | - | `True` | `customer_id` dolu mu. |

### 2.1 `line_type` değerleri

Öncelik sırası (ilk sağlanan kural geçerli): `duplicate` > `non_product` > `cancel` > `adjustment` > `sale`.

| Değer | Kesin kural | Satır |
|---|---|---:|
| `duplicate` | Ham 8 sütunun (`Invoice`...`Country`) tamamı daha önceki bir satırla aynı (ilk görülen korunur, `keep="first"`). İki sayfa arasındaki çakışmalar da buraya düşer. | 34,335 |
| `non_product` | Tekrar değilse ve `item_id`: bilinen kodlardan biri (`POST`, `DOT`, `M`, `C2`, `D`, `S`, `B`, `CRUK`, `PADS`, `BANK CHARGES`, `AMAZONFEE`, `ADJUST`, `ADJUST2`, `TEST001`, `TEST002`), `GIFT_` veya `TEST` ile başlıyor, ya da hiç rakam içermiyor. | 5,869 |
| `cancel` | Yukarıdakiler değilse ve `invoice` `C` ile başlıyor. | 17,914 |
| `adjustment` | Yukarıdakiler değilse ve (`invoice` `A` ile başlıyor, veya `price <= 0`, veya `qty < 0` ve iptal faturası değil). | 5,957 |
| `sale` | Geri kalan her satır. | 1,003,296 |

### 2.2 Bayraklar

- `cancelled`: yalnızca `sale` satırlarında True olabilir (6,227 satır). Eşleşme: aynı bilinen `customer_id`, aynı `item_id`, iptal `qty` = -satış `qty`,
  iptal zamanı >= satış zamanı. Her iptal, kendinden önceki en yakın eşleşmemiş satışı götürür (bire bir, kronolojik yığın). Müşterisiz iptal eşleşmez.
- `is_valid_sale` = `line_type == "sale"` ve `not cancelled` (997,069 satır). Talep hesabında yalnızca bu satırlar kullanılır.
- `is_bulk` = `is_valid_sale` ve `qty` > ürünün geçerli satış `qty` dağılımının 0.99 yüzdeliği (`bulk_quantile`) ve `qty >= 50`
  (6,352 satır). Yüzdelik tüm dönemden hesaplanır: **yalnızca analiz içindir, model hedefinde/özniteliklerinde kullanılmaz.**
- `customer_known` = `customer_id` NaN değil (%77.2).

## 3. Ürün tablosu (`data/processed/items.parquet`)

100 satır (United Kingdom, geçerli satışlardan seçilen ürünler). Seçim: aktif hafta payı >= 0.80, ilk satış verinin ilk 8 haftası içinde,
`n_invoices` (sonra `total_qty`) azalan sırasıyla ilk 100.

| Sütun | Tür | Birim | Örnek | Not |
|---|---|---|---|---|
| `item_id` | string | - | `85123A` | Anahtar. |
| `description` | string | - | `WHITE HANGING HEART T-LIGHT HOLDER` | En sık görülen boş olmayan açıklama. |
| `n_invoices` | int64 | fatura | `5229` | Ürünün geçerli, ülke içi satıldığı benzersiz fatura sayısı (tüm dönem). |
| `total_qty` | int64 | adet | `83711` | Tüm dönem toplam adet (aynı kapsam). Aralık 3,965 - 87,116. |
| `first_date`, `last_date` | datetime | gün | `2009-12-01` | İlk/son satış günü. |
| `active_week_share` | float64 | oran | `0.981` | Tam haftaların satış olan payı (min 0.837). |
| `adi` | float64 | hafta | `1.02` | Ortalama talepler arası aralık (formül aşağıda). |
| `cv2` | float64 | - | `0.343` | Sıfır olmayan haftalık talebin değişim katsayısı karesi. |
| `demand_class` | string | - | `smooth` | Syntetos-Boylan sınıfı. Bu veride yalnızca `smooth` (30) ve `erratic` (70). |
| `bulk_share` | float64 | oran | `0.206` | Ürün adedinin `is_bulk` olan kısmı (ülke içi geçerli satış). |
| `rank` | int64 | - | `1` | Seçim sırası (1 = en çok fatura). |

**ADI ve CV²** (tam haftalık seri q, sıfır olmayan haftaların indeksleri t_1 < ... < t_k, talep büyüklükleri v = q[t_i]):

- ADI = ortalama(t_(i+1) − t_i), yani sıfır olmayan talepler arası ortalama hafta sayısı.
- CV² = (std(v) / ortalama(v))², std popülasyon (ddof=0) standart sapmasıdır.
- Sıfır olmayan 2'den az hafta varsa ADI/CV² NaN ve sınıf `lumpy`.

**Syntetos-Boylan eşikleri:** ADI < 1.32 ve CV² < 0.49 → `smooth`; ADI < 1.32 ve CV² >= 0.49 → `erratic`;
ADI >= 1.32 ve CV² < 0.49 → `intermittent`; ADI >= 1.32 ve CV² >= 0.49 → `lumpy`. Seçilen ürünlerin ADI değerleri 1.01-1.20 olduğundan
hiçbiri aralıklı/lumpy değildir.

## 4. Haftalık tablo (`data/processed/weekly.parquet`)

10,400 satır = 100 ürün x 104 tam hafta (2009-12-07 ... 2011-11-28). Yalnızca United Kingdom geçerli satışları; baştaki/sondaki kısmi haftalar atılmıştır.
Satış olmayan hücreler 0'dır (hücrelerin %4.1'i sıfır talep).

| Sütun | Tür | Birim | Örnek | Not |
|---|---|---|---|---|
| `week` | datetime | hafta başı (pazartesi) | `2009-12-07` | Pazartesi-Pazar haftası. |
| `item_id` | string | - | `15056N` | |
| `qty` | float64 | adet | `743.0` | **Hedef.** Haftalık geçerli satış adedi. |
| `n_orders` | int64 | fatura | `15` | Ürünü içeren benzersiz fatura sayısı. |
| `n_customers` | int64 | müşteri | `9` | Benzersiz bilinen müşteri (müşterisiz satırlar sayılmaz). |
| `price` | float64 | GBP / adet | `3.43` | Haftalık gelir / adet; satış yoksa ileri, sonra geri doldurma. |
| `store_qty` | float64 | adet | `110062.0` | Tüm UK mağaza toplamı (seçili ürünlerle sınırlı değil), aynı hafta için tüm ürünlerde aynı değer. |
| `store_open_days` | int64 | gün | `6` | Haftada satış olan farklı gün sayısı (0-6). |

## 5. Tahmin dosyaları (`results/predictions_validation.parquet`, `results/predictions_test.parquet`)

Rolling-origin geri test çıktısı: 10 model (`lgbm_ens` + 9 temel yöntem). Doğrulama: 29 origin, 116,000 satır (10 model x 29 x 100 ürün x 4 ufuk).
Test: 17 origin (2011-07-11 ... 2011-10-31), 68,000 satır.

| Sütun | Tür | Birim | Örnek | Not |
|---|---|---|---|---|
| `model` | string | - | `lgbm_ens` | `lgbm_ens`, `naive`, `seasonal_naive_52`, `ma_4`, `ma_8`, `ma_13`, `mmed_8`, `seasonal_ma_8`, `ses`, `croston_sba`. |
| `origin` | datetime | hafta başı | `2011-07-11` | Eğitimde görülen son hafta (dahil). |
| `item_id` | string | - | `15056N` | |
| `week` | datetime | hafta başı | `2011-07-18` | Tahmin edilen hafta = `origin` + `h` hafta. |
| `h` | int64 | hafta | `1` | Ufuk, 1-4. |
| `y` | float64 | adet | `319.0` | Gerçek haftalık talep. |
| `pred` | float64 | adet | `81.72` | Nokta tahmin (>= 0). |
| `scale` | float64 | adet | `89.20` | MASE için ürün ölçeği, origin'e kadar olan geçmişten hesaplanır (> 0). |
| `split` | string | - | `test` | `validation` veya `test`. |

Notlar: WAPE = 100·Σ|y−pred|/Σy; Bias = Σpred/Σy; MASE = ortalama(|y−pred|/scale); WAPE_4w = (model, origin, ürün) başına 4 ufuk toplamları üzerinden WAPE
(`src/evaluation/metrics.py`).
