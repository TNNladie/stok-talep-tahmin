# Veri kalitesi raporu

Kaynak: UCI Online Retail II (1,067,371 ham satır). Üretim: `python -m src.data.clean`.

## Satır sayıları ve birimler (adım adım)

| Adım | Satır | Birim (qty toplamı) |
|---|---:|---:|
| Ham satırlar | 1,067,371 | 10,608,492 |
| `duplicate` | 34,335 | 198,713 |
| `non_product` | 5,869 | 15,342 |
| `cancel` | 17,914 | -467,739 |
| `adjustment` | 5,957 | -325,699 |
| `sale` | 1,003,296 | 11,187,875 |
| Satış, iptal ile eşleşen (`cancelled`) | 6,227 | 405,016 |
| Geçerli satış (`is_valid_sale`) | 997,069 | 10,782,859 |
| Geçerli satış, United Kingdom | 918,338 | 8,885,459 |
| Seçili ürünler (geçerli satış, ülke içi, tüm dönem) | 155,960 | 1,896,262 |

Not: satır etiketleri birbirini dışlar (öncelik: duplicate > non_product > cancel > adjustment > sale); `cancelled` ve
`is_valid_sale` `sale` satırlarının alt kümesidir. İptal ve düzeltme satırlarında birimler negatif olabilir.
Sayfalar arası tekrar: iki sayfa arasında 22,523 (benzersiz) birebir aynı satır var; bunlar `duplicate` olarak etiketlenir.

## Ürün olmayan stok kodları (`non_product`)

`POST` (2,086), `DOT` (1,425), `M` (1,392), `C2` (277), `D` (173), `S` (101), `BANK CHARGES` (100), `ADJUST` (67), `AMAZONFEE` (36), `GIFT_0001_30` (29), `GIFT_0001_20` (29), `DCGSSGIRL` (25), `DCGSSBOY` (23), `PADS` (19), `CRUK` (16), `GIFT_0001_10` (16), `TEST001` (15), `GIFT_0001_50` (8), `GIFT_0001_40` (7), `B` (6), `GIFT_0001_80` (4), `ADJUST2` (3), `GIFT_0001_70` (3), `GIFT_0001_90` (2), `GIFT_0001_60` (2), `TEST002` (2), `DCGSLBOY` (1), `DCGSLGIRL` (1), `GIFT` (1)

Kural: bilinen kod listesi (POST, DOT, M, C2, D, S, B, CRUK, PADS, BANK CHARGES, AMAZONFEE, ADJUST, ADJUST2, TEST001,
TEST002), `GIFT_`/`TEST` önekli kodlar ve hiç rakam içermeyen tüm kodlar.

## İptal eşleştirme

- İptal satırı: 17,914 (müşterisi bilinen: 17,586); toplam 467,739 birim.
- Bir satışla eşleşen iptal: 6,227 (34.8%); etkilenen birim: 405,016.
- Eşleşmeyen iptal: 11,687 (müşterisiz, önceki satışı veri dışında kalan veya miktarı tam tutmayan iptaller).
- Satış satırlarının 0.6%'i iptal edilmiş sayılıyor.
- Eşleşme kuralı: aynı müşteri + ürün, iptal miktarı = -satış miktarı, iptal zamanı >= satış zamanı, en yakın eşleşmemiş
  satış, bire bir.

## Seçilen ürünler

- Ülke: United Kingdom; seçilen ürün sayısı: 100 (hedef 100).
- Seçim: aktif hafta payı >= 0.8, ilk satış verinin ilk 8 haftasında,
  sipariş sayısına göre sıralı.
- Talep sınıfı (Syntetos-Boylan): erratic: 70, smooth: 30.
- Toptan (`is_bulk`) birim payı: tüm geçerli satışlarda 18.17%, United Kingdom geçerli satışlarında 15.90%,
  seçili ürünlerde 15.51%.
  Etiket tüm dönemi kullanır; yalnızca analiz içindir, model hedefinde kullanılmaz.

## Zaman aralığı

- Ham veri: 2009-12-01 - 2011-12-09.
- Haftalık tablo: 2009-12-07 - 2011-11-28, 104 tam hafta (Pzt-Paz);
  baştaki ve sondaki kısmi haftalar atıldı. Tablo 10,400 satır (100 ürün x 104 hafta).

## Gözlemler

- Mağaza açık gün sayısı <= 3 olan haftalar: 2009-12-21 (3 gün), 2009-12-28 (0 gün), 2010-12-27 (0 gün). Yılbaşı kapanışı bu haftalarda görünüyor.
- Mağaza düzeyi en yüksek haftalık hacim: 2010-09-27 haftası (210,229 birim); toptan (`is_bulk`) kalemlerin payı 51%; en büyük tek fatura 524174 (87,167 birim, haftanın 41%'i).
  Bu zirve büyük ölçüde tek seferlik toptan sipariş(ler)den gelir, mevsimsel bir yapı olarak yorumlanmamalıdır;
  `store_qty` tek seferlik toptan faturalara duyarlıdır.
- Geçerli satış satırlarının 22.7%'inde müşteri numarası yok; `n_customers` yalnızca bilinen müşterileri sayar.
- Seçili ürün x hafta hücrelerinin 4.1%'i sıfır talep (eksik hafta sıfırla dolduruldu).
- İptallerin yalnızca 34.8%'i bir satışla birebir eşleşiyor; kalan iptaller satış
  tablosundan hiçbir şey düşmez.
