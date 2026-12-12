# Küçük İşletmeler İçin Yapay Zekâ Destekli Stok Talep Tahmin Sistemi

Geçmiş satış verilerinden ürün bazında **haftalık talep tahmini** (4 hafta ufuk) üreten ve bunu
**güvenlik stoku, yeniden sipariş noktası ve sipariş önerisine** çeviren karar destek sistemi.
Bitirme projesi, 4 kişilik ekip. Veri: UCI Online Retail II (100 ürün, 104 hafta).

## Öne çıkan özellikler

- **Nokta tahmin:** 9 temel yöntem ve doğrudan çok ufuklu global LightGBM topluluğu (`lgbm_ens`); seçim yalnızca doğrulama döneminde yapılır.
- **Değerlendirme:** rolling-origin (29 doğrulama + 17 test origin'i); WAPE, WAPE_4w, MASE, Bias. Diebold-Mariano ve blok bootstrap ile anlamlılık.
- **Aralık tahmini:** haftalık ve 2/4 haftalık toplam talep için q05–q95 kantilleri; %80 ve %90 aralıklar (artık yöntemi).
- **Stok politikası:** güvenlik stoku, yeniden sipariş noktası, sipariş önerisi, Monte Carlo stok simülasyonu; nokta ve kantil politikalarının maliyet ve dolum karşılaştırması.
- **Açıklanabilirlik:** segment hataları, artık normalliği analizi ve SHAP özellik önemi.
- **Karar destek ekranı:** "Depo Etiketi" Streamlit uygulaması (sipariş fişi, %80 aralık bandı, sipariş listesi indirme, CSV stok yükleme).
- **Veri hazırlığı:** satırlar etiketlenir (duplicate, non_product, cancel, adjustment, sale), iptaller eşleştirilir, otomatik veri kalitesi raporu üretilir.

## Hızlı başlangıç

```bash
git clone https://github.com/<kullanici>/stok-talep-tahmin.git
cd stok-talep-tahmin
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install       # bağımlılıklar
make data          # Online Retail II indir + temizle + haftalık tablo + veri kalitesi raporu
make run           # temel yöntemler + model + kuantil aşamaları + stok simülasyonu
make forecast      # sonraki 4 hafta tahmini ve sipariş önerisi (results/forecast_next_4w.csv)
make app           # Streamlit karar destek ekranı
make test          # pytest
make demo          # internetsiz sentetik veriyle tüm akış
```

Tam deney zinciri (isteğe bağlı): `make baselines`, `make validate`, `make test-stage`, `make quantile`, `make analysis`.

- `make quantile`: kantil tahminleri (doğrulama ve test), stok maliyet tablosu ve stok simülasyonu.
- `make analysis`: segment hataları, artık normalliği ve SHAP analizi (`python -m src.analysis`).

## Akış

```
Ham satışlar (UCI) -> satır etiketleme (duplicate / non_product / cancel / adjustment / sale,
                      iptal eşleştirme, toptan etiketi) + veri kalitesi raporu
 -> ürün seçimi (UK, sipariş sıklığı, aktif hafta payı >= 0.8) -> haftalık ürün x hafta tablosu
 -> 9 temel yöntem + doğrudan çok ufuklu global LightGBM topluluğu
 -> rolling-origin değerlendirme (doğrulama 29, test 17 origin) -> WAPE / WAPE_4w / MASE / Bias
 -> sonraki 4 hafta tahmini -> kantil tahminler (artık yöntemi) -> güvenlik stoku + yeniden sipariş noktası
 -> stok simülasyonu ve maliyet karşılaştırması -> Streamlit ekranı
```

## Öne çıkan sonuçlar (test dönemi, 17 origin)

| Model | WAPE | WAPE_4w | Bias |
|---|---:|---:|---:|
| **lgbm_ens** | **52.86** | **37.74** | 0.862 |
| mmed_8 | 53.38 | 41.83 | 0.730 |
| croston_sba | 54.03 | 39.42 | 0.833 |
| ma_13 | 55.09 | 40.41 | 0.879 |

Dürüst özet: model en iyi temel yöntemi haftalık WAPE'de yalnızca %1.0 geçiyor (anlamlı değil; %10 hedefi sağlanmadı).
4 haftalık toplamda `mmed_8`'e göre %9.8 daha iyi (anlamlı). Ayrıntılar ve sınırlamalar raporlarda.

Aralık ve stok politikası (test dönemi): aynı nominal %95 hedefte kantil politikası toplam maliyeti yaklaşık %20 düşürdü (23,452; `lgbm_ens` nokta+normal 29,466), ancak bu bedava bir kazanç değil: esas olarak daha çok stok tutuyor (ortalama 479 ve 325 adet) ve hedefine gerçekten ulaşıyor (dolum oranı 0.945 ve 0.891; nokta+normal, modelin eksik tahmin yanlılığı yüzünden hedefin altında kalıyor). Aynı stokta iki politika eşit ya da nokta+normal biraz iyi; her politikanın kendi maliyet-optimal hizmet düzeyinde sabit tedarikte fark ±%6 içinde, rastgele 1-2 hafta tedarikte kantil politikası yaklaşık %12 daha ucuz. Yani kantil politikasının değeri kalibrasyonda (söz verilen hizmet düzeyi gerçekten sağlanıyor) ve tedarik süresi belirsizliğine dayanıklılıkta; sonuçlar maliyet parametrelerine duyarlıdır. Ayrıntı ve duyarlılık özeti: [reports/denetim_raporu_2.md](reports/denetim_raporu_2.md). Haftalık %80 aralık test döneminde %78.8 kapsadı. Sınırlama: ürünler arası havuzlanmış artıklar nedeniyle düzenli ürünler fazla, oynak ürünler biraz az kapsanıyor.

## Karar destek ekranı (`make app`)

Ekran, küçük bir toptancının her pazartesi "bu hafta hangi üründen kaç adet sipariş etmeliyim?" sorusunu belirsizliğiyle birlikte cevaplar.
Tasarım dili (palet ve raf etiketi, sarı = sipariş, kırmızı = stoksuz kalma riski, mavi = belirsizlik bandı) [reports/tasarim/tasarim_sistemi.md](reports/tasarim/tasarim_sistemi.md) ve [reports/tasarim/tasarim_felsefesi.md](reports/tasarim/tasarim_felsefesi.md) içinde açıklanmıştır.

![Arayüz tasarım maketi](reports/tasarim/arayuz_tasarimi.png)

Uygulama sipariş fişi, %80 ve %90 aralık bandı, Monte Carlo stok yelpazesi, sipariş listesi indirme ve CSV stok şablonu ile yüklemeyi içerir. "Stoksuz kalma olasılığı" kutusu, siparişin gelmesinden sonra tahmin ufku içinde en az bir hafta stoksuz kalma olasılığıdır (eldeki stok ve önerilen sipariş verildiğinde, haftalar arası bağımlılıkla simüle edilir; yeni sipariş varsayılmaz). Eldeki stok CSV'sinde `1240`, `1.240` ve `"1,240"` kabul edilir; virgüllü ondalık reddedilir. Ayrıntılar: [reports/model_raporu.md](reports/model_raporu.md#13-arayüz).

## Raporlar ve belgeler

- [reports/model_raporu.md](reports/model_raporu.md): ana rapor (yöntem, sonuçlar, kantil tahmin, stok maliyeti, sınırlamalar)
- [reports/analiz_raporu.md](reports/analiz_raporu.md): segment hataları, artık normalliği, SHAP açıklanabilirliği
- [reports/veri_kalitesi.md](reports/veri_kalitesi.md): otomatik veri kalitesi raporu
- [reports/denetim_raporu.md](reports/denetim_raporu.md): bağımsız denetim
- [reports/denetim_raporu_2.md](reports/denetim_raporu_2.md): stok maliyet karşılaştırmasının duyarlılık denetimi (yazım aşamasında)
- [reports/tasarim/](reports/tasarim/): arayüz tasarım sistemi, felsefe, maket ve ekran görüntüsü
- [docs/veri_sozlugu.md](docs/veri_sozlugu.md): ham, etiketli, ürün ve haftalık tabloların sütun tanımları

## Klasör yapısı

```
.github/workflows/ci.yml     # CI: ruff + pytest
configs/config.yaml          # tüm parametreler (veri, doğrulama/test dönemleri, stok, maliyet)
src/config.py                # yapılandırma yükleyici
src/data/                    # download.py, clean.py (etiketleme, haftalık tablo, kalite raporu), demo.py
src/features/weekly.py       # çok ufuklu öznitelik üretimi
src/models/baselines.py      # 9 temel yöntem
src/models/gbm.py            # LightGBM, FINAL_CONFIG, topluluk
src/models/quantile.py       # kantil tahminleri (lgbm ve artık yöntemi)
src/evaluation/              # metrics.py, backtest.py (rolling origin)
src/inventory/               # policy.py (güvenlik stoku, ROP), simulate.py (stok simülasyonu)
src/ui/logic.py              # uygulamanın hesaplama mantığı (arayüzden ayrı)
src/analysis.py              # segment, artık normalliği, SHAP analizi
src/evaluate_baselines.py    # temel yöntem değerlendirmesi
src/train_model.py           # deneyler, doğrulama, tek seferlik test
src/make_figures.py          # rapor şekilleri
src/pipeline.py              # uçtan uca akış (--forecast, --demo)
app/streamlit_app.py         # karar destek ekranı (Depo Etiketi)
app/theme.css                # ekran teması
.streamlit/config.toml       # Streamlit ayarları
tests/                       # pytest (veri, model, kantil, stok, analiz, uygulama, akış)
docs/veri_sozlugu.md         # sütun tanımları
notebooks/                   # deneysel not defteri klasörü (şu an boş)
results/                     # CSV çıktılar (parquet tahminler git dışı)
reports/                     # raporlar, figures/ (şekiller), tasarim/ (arayüz tasarımı)
data/                        # ham ve işlenmiş veri (git dışı)
Makefile                     # make hedefleri (install, data, run, quantile, analysis, app, test ...)
requirements.txt             # bağımlılıklar
```

## Ekip

| Rol | Sorumluluk |
|---|---|
| Öğrenci 1 | Veri seti, literatür, temizleme |
| Öğrenci 2 | Baseline ve zaman serisi deneyleri |
| Öğrenci 3 | ML modelleri ve stok kuralları |
| Öğrenci 4 | Arayüz, entegrasyon ve test |

## Çalışma kuralları

- Her iş bir Issue -> `feat/<ad>` dalı -> Pull Request -> 1 onay -> `main`.
- CI her PR'da `ruff check src app tests` ve `pytest` çalıştırır.
- Model seçimi yalnızca doğrulama döneminde yapılır; test bir kez çalıştırılır.
- Yapay zekâ destekli çalışma `CLAUDE.md` kurallarına uyar.
