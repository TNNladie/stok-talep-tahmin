# Küçük İşletmeler İçin Yapay Zekâ Destekli Stok Talep Tahmin Sistemi

Geçmiş satış verilerinden ürün bazında **haftalık talep tahmini** (4 hafta ufuk) üreten ve bunu
**güvenlik stoku, yeniden sipariş noktası ve sipariş önerisine** çeviren karar destek sistemi.
Bitirme projesi, 4 kişilik ekip. Veri: UCI Online Retail II (100 ürün, 104 hafta).

## Hızlı başlangıç

```bash
git clone https://github.com/<kullanici>/stok-talep-tahmin.git
cd stok-talep-tahmin
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install       # bağımlılıklar
make data          # Online Retail II indir + temizle + haftalık tablo + veri kalitesi raporu
make run           # temel yöntemler + model + stok simülasyonu
make forecast      # sonraki 4 hafta tahmini ve sipariş önerisi (results/forecast_next_4w.csv)
make app           # Streamlit karar destek ekranı
make test          # pytest
make demo          # internetsiz sentetik veriyle tüm akış
```

Tam deney zinciri (isteğe bağlı): `make baselines`, `make validate`, `make test-stage`.

## Akış

```
Ham satışlar (UCI) -> satır etiketleme (duplicate / non_product / cancel / adjustment / sale,
                      iptal eşleştirme, toptan etiketi) + veri kalitesi raporu
 -> ürün seçimi (UK, sipariş sıklığı, aktif hafta payı >= 0.8) -> haftalık ürün x hafta tablosu
 -> 9 temel yöntem + doğrudan çok ufuklu global LightGBM topluluğu
 -> rolling-origin değerlendirme (doğrulama 29, test 17 origin) -> WAPE / WAPE_4w / MASE / Bias
 -> sonraki 4 hafta tahmini -> güvenlik stoku + yeniden sipariş noktası -> stok simülasyonu -> Streamlit ekranı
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

## Raporlar

- [reports/model_raporu.md](reports/model_raporu.md): ana rapor (yöntem, sonuçlar, stok simülasyonu, sınırlamalar)
- [reports/veri_kalitesi.md](reports/veri_kalitesi.md): otomatik veri kalitesi raporu
- [reports/denetim_raporu.md](reports/denetim_raporu.md): bağımsız denetim

## Klasör yapısı

```
configs/config.yaml          # tüm parametreler (veri, doğrulama/test dönemleri, stok)
src/data/                    # download.py, clean.py (etiketleme, haftalık tablo, kalite raporu), demo.py
src/features/weekly.py       # çok ufuklu öznitelik üretimi
src/models/baselines.py      # 9 temel yöntem
src/models/gbm.py            # LightGBM, FINAL_CONFIG, topluluk
src/evaluation/              # metrics.py, backtest.py (rolling origin)
src/inventory/               # policy.py (güvenlik stoku, ROP), simulate.py (stok simülasyonu)
src/evaluate_baselines.py    # temel yöntem değerlendirmesi
src/train_model.py           # deneyler, doğrulama, tek seferlik test
src/make_figures.py          # rapor şekilleri
src/pipeline.py              # uçtan uca akış (--forecast, --demo)
app/streamlit_app.py         # karar destek ekranı
tests/                       # pytest
results/                     # CSV çıktılar (parquet tahminler git dışı)
reports/                     # raporlar ve figures/
data/                        # ham ve işlenmiş veri (git dışı)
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
