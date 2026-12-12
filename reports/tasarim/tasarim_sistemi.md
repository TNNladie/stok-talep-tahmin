# Tasarım sistemi: "Depo Etiketi"

**Kullanıcı:** Birleşik Krallık'ta hediyelik eşya satan küçük bir toptancının sahibi veya depo sorumlusu.
**Ekranın tek işi:** Her pazartesi "bu hafta hangi üründen kaç adet sipariş etmeliyim?" sorusunu, ne kadar emin olduğumuzla birlikte cevaplamak.

## Felsefe
Depoda bilgi etiketlerde yaşar: palet etiketleri, raf kodları, sevk fişleri ve zemin çizgileri. Bu dil gösteriş yapmaz, ilk bakışta okunur. Ekran da aynı ilkeyle çalışır: her ürün bir etiket gibi okunur. Stok kodu daktilo harfiyle, sipariş adedi kalın ve dar etiket harfiyle yazılır. Belirsizlik süs olarak değil, mavi bir bant olarak çizilir. Rengin anlamı vardır: sarı yalnızca "sipariş ver" demektir, kırmızı yalnızca "stoksuz kalma riski" demektir. Bunların dışında renk kullanılmaz. Her hizalama ve aralık titizlikle ayarlanır, hiçbir öğe şans eseri orada değildir.

## Renk (adlandırılmış)
| Ad | Hex | Kullanım |
|---|---|---|
| Raf grisi | `#E8EBEE` | sayfa zemini |
| Kâğıt | `#FBFCFD` | kart / etiket yüzeyi |
| Lacivert mürekkep | `#16233A` | metin, gerçek satış çizgisi |
| Aralık mavisi | `#3D6FB6` | tahmin çizgisi; bantlar %18 (90%) ve %32 (80%) opaklık |
| Forklift sarısı | `#F2B705` | YALNIZCA sipariş eylemi: sipariş adedi şeridi, sipariş-tamamlama çizgisi |
| Stoksuz kırmızısı | `#C2412D` | YALNIZCA stoksuz kalma riski / olasılığı |
| Çizgi grisi | `#C5CCD4` | ayırıcılar, eksen çizgileri |

## Yazı
- **Gösterim:** Big Shoulders (Bold), dar, depo şablonu hissi. Yalnızca büyük sayılar (sipariş adedi) ve bölüm başlıklarında. Büyük harf, harf aralığı +2%.
- **Gövde:** Instrument Sans (Regular/Bold), arayüz metni ve etiketler, cümle düzeni.
- **Veri:** IBM Plex Mono: stok kodları (85123A), tarih, tablo sayıları, eksen etiketleri.
- Ölçek: 64 / 32 / 20 / 15 / 13 px.

## Yerleşim
```
┌ yan panel ───────────┐┌ ana alan ───────────────────────────────────────────────┐
│ DEPO ETİKETİ (logo)  ││ ┌ SİPARİŞ FİŞİ (imza öğe) ─────────────┐ ┌ 3 küçük olgu ┐ │
│ Ürün ara / seç       ││ │▚▚ sarı-lacivert tehlike şeridi (sol) │ │ Hedef stok   │ │
│ Eldeki stok [ 120 ]  ││ │ 85123A · WHITE HANGING HEART T-LIGHT │ │ Güvenlik st. │ │
│ Hizmet düzeyi        ││ │ BU HAFTA SİPARİŞ ET                  │ │ Stoksuz kalma│ │
│ (90 | 95 | 99)       ││ │ 1.240 adet   (Big Shoulders 64px)    │ │ olasılığı %  │ │
│ Tedarik süresi 1 hf  ││ └──────────────────────────────────────┘ └──────────────┘ │
│                      ││ Talep: geçmiş + 4 haftalık tahmin, 80/90 bantları,       │
│ Veri tarihi          ││ sarı kesikli "hedef stok" çizgisi                        │
└──────────────────────┘│ Stok seyri (Monte Carlo yelpazesi, 4 hafta)              │
                        │ Sekmeler: Sipariş listesi | Model başarısı | Veri yükle  │
                        └──────────────────────────────────────────────────────────┘
```
- **İmza öğe:** Sipariş fişi, palet etiketi gibi tasarlanır: kâğıt yüzeyi, ince kesik kenar. Sipariş gerekiyorsa sol kenarda sarı-lacivert 45° tehlike şeridi bulunur. Sipariş gerekmiyorsa şerit yoktur ve "Sipariş gerekmiyor" yazar. Sayfanın tek cesur öğesi budur, geri kalan her şey sakin tutulur.
- Köşe yarıçapı 4 px; gölge yok, 1 px çizgi grisi kenarlık.
- Grafikler: arka plan kâğıt rengi, ızgara yalnızca yatay ve çizgi grisi, eksen yazıları Plex Mono 12 px.

## Dil
- Sade Türkçe ve eylem fiilleri kullanılır: "Sipariş listesini indir", "CSV yükle". "Submit" ya da "işle" gibi teknik sözcükler kullanılmaz.
- Boş veya hata durumunda ne yapılacağı yazılır. Örnek: "Henüz tahmin yok. Terminalde `make run` çalıştırın."
