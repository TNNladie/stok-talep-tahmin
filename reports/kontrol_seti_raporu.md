# Kontrol seti raporu: genelleme kontrolü (Sprint 8)

Dal: `yeniden-kurulum` · Veri: Kaggle Store Item Demand Forecasting · Tüm sayılar `results/store_item_*.csv` dosyalarındandır.
Üretim: `python -m src.evaluate_store_item --stores 1 2 3` (toplam süre yaklaşık 275 sn, 4 çekirdek).

## 1. Amaç

Online Retail II üzerinde doğrulamayla seçilen nihai model (`gbm.FINAL_CONFIG`, `lgbm_ens`), **hiçbir yeniden ayar yapılmadan** başka bir veri
kümesinde çalıştırılır. Soru: modelin ve toplulukta kullanılan ağırlıkların kazancı farklı bir talep yapısına taşınıyor mu? Bu bir
genelleme kontrolüdür; yeni model seçimi yapılmaz, test sonucuna göre hiçbir ayar değiştirilmez.

## 2. Veri

- `data/raw/store_item/train.csv`: 913,000 günlük satır, 10 mağaza x 50 ürün, 2013-01-01 ... 2017-12-31, eksik gün yok, sıfır satış yok.
- Günlük, temiz ve düzgün mevsimli (güçlü yıllık yapı, hafta içi etkisi, yavaş trend). Online Retail II'deki toptan sipariş sıçramaları yok.
- **Kullanılan seri sayısı: 150** (mağaza 1-3 x 50 ürün). Tek koşu 500 seride tahminen 16 dk sürecekti (ölçüm: 4 origin x tüm modeller
  77 sn, 50 origin için yaklaşık 13 tur); önceden belirlenen 10 dk sınırı aşıldığı için 1-3. mağazalarla çalışıldı. Sonuçlar
  bu 150 seri için geçerlidir; 10 mağazanın tamamı için `--stores` verilmeden çalıştırılabilir.
- Seri başına haftalık ortalama satış 116-789 adet; haftalık sıfır oranı %0.

## 3. Ön işleme (`src/data/store_item.py`)

Günlük veri, projenin haftalık şemasına dönüştürülür: `week, item_id, qty, n_orders, n_customers, price, store_qty, store_open_days`.

| Sütun | Üretim | Not |
|---|---|---|
| `week` | pazartesi başlangıçlı hafta | yalnızca tam haftalar (2013-01-07 ... 2017-12-25, 260 hafta) |
| `item_id` | `S{mağaza}_I{ürün}` (tek mağazada `I{ürün}`) | |
| `qty` | haftalık satış toplamı | |
| `n_orders` | haftada satışı > 0 olan gün sayısı | **vekil**; gerçek sipariş sayısı yok, veride hep 7 |
| `n_customers` | `n_orders` ile aynı | **vekil**; müşteri bilgisi yok |
| `price` | sabit 1.0 | veride fiyat yok; fiyat öznitelikleri sabit kalır (bilgi taşımaz) |
| `store_qty` | aynı mağazadaki tüm serilerin haftalık toplamı | |
| `store_open_days` | mağazada satış olan gün sayısı | veride hep 7 (sabit) |

Sınırlama: `src/features/weekly.py` mağaza toplamını haftaya göre `first()` ile alır (tek mağaza varsayımı). Çok mağazalı tabloda bu,
alfabetik olarak ilk serinin mağazasının toplamıdır; mağaza düzeyi öznitelikler (`store_*`, `item_share_13`, `ya_store_idx`) bu yüzden
diğer mağazalar için yaklaşık kalır. Mağazalar birbirine benzer ölçekte olduğundan etkisi küçük beklenir ama ölçülmemiştir.

## 4. Yöntem

- Rolling-origin, ufuk 4 hafta, origin adımı 2 hafta.
- Doğrulama: origin'ler 2016-01-04 ... 2016-12-19 (26 origin; 2016-12-26 adım ızgarasına düşmez).
- Test: origin'ler 2017-01-02 ... 2017-11-20 (24 origin; 4 gelecek hafta verinin içinde kalmalı).
- Model: `FINAL_CONFIG` aynen (ölçekli L1 hedef, 5 tohum, `num_leaves=7`, `min_child_samples=100`, 250 ağaç, `item_id` kategorik, ölçek `mean_26`),
  topluluk ağırlıkları 0.6 `lgbm` / 0.2 `mmed_8` / 0.2 `seasonal_ma_8`. **Ayar yapılmadı**, bu veri için hiçbir parametre değiştirilmedi.
- Karşılaştırma: 9 temel yöntem. İkincil satırlar: saf LightGBM (`lgbm`, topluluksuz) ve `seasonal_naive_52` (yıllık mevsimsellik güçlü olduğu için).
- Uygulama notu: `lgbm_ens` tahminleri, `lgbm`, `mmed_8` ve `seasonal_ma_8` tahminlerinden doğrusal olarak kurulur (aynı sonuç, LightGBM tek kez eğitilir).
- Ölçütler Online Retail II raporuyla aynıdır (WAPE, MAE, Bias, MASE, WAPE_4w).

## 5. Sonuçlar

**Test** (24 origin, 150 seri, 14,400 satır/model; `results/store_item_test.csv`):

| Model | WAPE | MAE | Bias | MASE | WAPE_4w |
|---|---:|---:|---:|---:|---:|
| `lgbm` (saf, ikincil) | 4.01 | 18.73 | 1.008 | 0.721 | 2.35 |
| **`lgbm_ens` (nihai yapılandırma)** | **4.47** | 20.90 | 1.000 | 0.795 | 2.90 |
| `seasonal_ma_8` (en iyi temel) | 4.76 | 22.24 | 1.003 | 0.842 | 3.04 |
| `seasonal_naive_52` | 5.93 | 27.72 | 0.964 | 1.054 | 4.05 |
| `ses` | 8.50 | 39.77 | 0.994 | 1.471 | 7.35 |
| `naive` | 8.55 | 39.98 | 0.996 | 1.483 | 7.37 |
| `ma_4` | 9.62 | 44.99 | 0.986 | 1.649 | 8.69 |
| `mmed_8` | 11.84 | 55.36 | 0.974 | 2.020 | 11.07 |
| `ma_8` | 12.01 | 56.15 | 0.978 | 2.046 | 11.27 |
| `croston_sba` | 14.35 | 67.11 | 0.921 | 2.446 | 13.50 |
| `ma_13` | 14.94 | 69.85 | 0.974 | 2.540 | 14.30 |

**Doğrulama** (26 origin; `results/store_item_validation.csv`): `lgbm` 4.41 / 2.59, `seasonal_ma_8` 4.73 / 2.82, `lgbm_ens` 5.03 / 3.51,
`ses` 8.57 / 7.39, `seasonal_naive_52` 8.58 / 7.76 (WAPE / WAPE_4w). Sıralama testle aynıdır; topluluk doğrulamada da saf LightGBM'in gerisindedir.

**Şekiller:** `reports/figures/kontrol_seti_karsilastirma.png` (test WAPE ve WAPE_4w, tüm modeller) ve
`reports/figures/kontrol_seti_ornek.png` (hacme göre düşük/orta/yüksek 3 seri: gerçek haftalık satış, `lgbm_ens` h=1 ve en iyi temel yöntem h=1).

## 6. Anlamlılık (test)

Origin'ler üzerinde dairesel blok bootstrap (blok uzunluğu 3, 2000 tekrar, tohum 42). Fark = model - referans (yüzde puan; negatif model lehine).
En iyi temel yöntem testte seçildi (`seasonal_ma_8`, hem WAPE hem WAPE_4w için); bu, referansı olduğundan güçlü gösterir. (`results/store_item_significance.csv`)

| Karşılaştırma | Ölçüt | Fark | %95 GA | Origin kazanımı |
|---|---|---:|---|---:|
| `lgbm_ens` - `seasonal_ma_8` | WAPE | -0.29 | [-0.83, 0.17] | 12/24 |
| `lgbm_ens` - `seasonal_ma_8` | WAPE_4w | -0.13 | [-0.89, 0.50] | 10/24 |
| `lgbm` - `seasonal_ma_8` | WAPE | -0.75 | [-1.39, -0.26] | 21/24 |
| `lgbm` - `seasonal_ma_8` | WAPE_4w | -0.69 | [-1.39, -0.14] | 18/24 |
| `lgbm_ens` - `lgbm` | WAPE | +0.46 | [0.25, 0.74] | 3/24 |

## 7. Yorum

- **Hata düzeyi çok daha düşük.** Online Retail II'de haftalık WAPE yaklaşık %50 civarında bir tabana takılıyordu (toptan siparişler);
  burada en iyi yöntemler %4-5 düzeyinde. Bu veri düzgün ve neredeyse gürültüsüz bir mevsimsel yapıya sahip, dolayısıyla iki sonuç
  doğrudan karşılaştırılacak mutlak sayılar değildir; yalnızca göreli sıralama bilgi verir.
- **Nihai topluluk burada belirgin bir kazanç getirmedi.** `lgbm_ens`, en iyi temel yönteme göre haftalık WAPE'de -0.29 puan (-%6)
  alıyor, ancak güven aralığı sıfırı içeriyor; fark anlamlı değil. Online Retail II'deki sonuç da benzerdi (-0.52 puan, anlamlı değil;
  anlamlılık yalnızca WAPE_4w'daydı). Bu veride WAPE_4w'da bile anlamlı bir kazanç yok.
- **Topluluk ağırlıkları bu veriye taşınmadı.** Online Retail II'de `mmed_8` güçlü bir temel yöntemdi ve ağırlığı 0.2 verildi; burada
  `mmed_8` %11.8 WAPE ile zayıf (düzenli mevsimsel veride medyan gecikir). Topluluk, saf LightGBM'den 3 origin hariç hepsinde kötü
  (+0.46 puan, GA [0.25, 0.74]). Yani "ağırlıkları yeniden ayarlamadan taşı" kararı bu veride bir bedel ödetti; ağırlıkların veriye bağlı olduğu
  görülüyor. Bu bir tek-veri gözlemidir; ağırlıkları test bulgusuna göre değiştirmedik.
- **Modelin çekirdeği (saf LightGBM) genelleşiyor.** Ayar yapılmadan en iyi temel yönteme göre haftalık WAPE'de -0.75 puan (-%16), WAPE_4w'da
  -0.69 puan (-%23), iki ölçütte de anlamlı (21/24 ve 18/24 origin). Bu, ikincil bir analizdir (ana yapılandırma topluluktur) ve
  referans testte seçildiği için kazanç iyimser olabilir. Ayrıca Online Retail II'de saf LightGBM ayrı raporlanmadı, bu yüzden aynı sıfır-ayar iddiası orada karşılaştırılamaz.
- **Güçlü yıllık mevsimsellik** `seasonal_ma_8` (MA x yıllık oran) ve `seasonal_naive_52` temel yöntemlerini öne çıkardı (4.76 ve 5.93);
  mevsimsel olmayan yöntemler 8.5-15 arasında kaldı. Modelin yıl-öncesi öznitelikleri (`ya_*`) bu yapıyı kullanıyor olabilir; öznitelik ablasyonu yapılmadı.
- **Bias** tüm iyi modellerde 1'e çok yakın (0.99-1.01); Online Retail II'deki eksik tahmin eğilimi (0.86) burada yok.

## 8. Sınırlamalar

- 150 seri (mağaza 1-3); `price`, `n_customers`, `n_orders` vekil veya sabit olduğundan bu öznitelik grupları bilgi taşımıyor, genelleme
  kontrolü modelin tam öznitelik gücünü sınamıyor.
- Tek bir bölünme (2017); test origin'leri örtüşen ufuklar nedeniyle bağımlı, blok bootstrap bunu kısmen hesaba katıyor.
- Sentetik benzeri, aşırı düzgün veri: sonuçlar gerçek perakende talebine doğrudan taşınmamalıdır.
- Karşılaştırmalı iddia: "model farklı bir veri kümesinde en iyi temel yönteme göre anlamlı biçimde daha iyi" **topluluk için doğrulanmadı**, saf LightGBM için doğrulandı.
