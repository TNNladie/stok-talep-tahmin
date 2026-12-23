# Küçük İşletmeler İçin Yapay Zekâ Destekli Stok Talep Tahmin ve Sipariş Karar Destek Sistemi

Geçmiş satış verilerinden ürün bazında **haftalık talep tahmini** (4 hafta ufuk) üreten, tahmini
**belirsizlik aralıklarıyla** birlikte sunan ve bunu **güvenlik stoku, hedef stok ve sipariş önerisine** çeviren
bir karar destek sistemidir. Bir üniversite bitirme projesi olarak (4 kişilik ekip) UCI Online Retail II verisi
üzerinde (100 ürün, 104 hafta) geliştirilmiş ve "Depo Etiketi" adlı bir Streamlit arayüzüne bağlanmıştır.

Güncel sürüm `main` dalındadır; CI her push ve PR'da `ruff check src app tests` ve `pytest` çalıştırır.

## Ekran görüntüsü

![Depo Etiketi: ana ekran](reports/tasarim/arayuz_ekran_ana.png)

Tasarım maketi: [PNG](reports/tasarim/arayuz_tasarimi.png) · [PDF](reports/tasarim/arayuz_tasarimi.pdf).
Tasarım dili: [tasarim_sistemi.md](reports/tasarim/tasarim_sistemi.md), [tasarim_felsefesi.md](reports/tasarim/tasarim_felsefesi.md).

## Ne yapar?

- **Haftalık 4 hafta tahmin:** 100 ürün için sonraki 4 haftanın talebi (pazartesi-pazar haftaları).
- **Tahmin aralıkları:** haftalık ve 2/3/4 haftalık toplam talep için q05-q95 kantilleri; %80 ve %90 aralık bandı.
- **Sipariş önerisi:** %90, %95 ve %99 hizmet düzeyi ve 1 veya 2 hafta tedarik süresi için hedef stok, güvenlik stoku ve "bu hafta kaç adet sipariş et".
- **Monte Carlo stoksuz kalma olasılığı:** siparişin gelmesinden sonra tahmin ufku içinde en az bir hafta stoksuz kalma olasılığı ve stok yelpazesi (p10-p90).
- **Stok senaryoları:** seçili ürün için az stok ve fazla stok durumlarını yan yana karşılaştırır (sipariş miktarı, tükenme olasılığı, 4. hafta sonu stok).
- **Sipariş listesi dışa aktarma:** tüm ürünler için tek tıkla CSV (`siparis_listesi.csv`).
- **CSV ile stok yükleme:** `item_id,on_hand` sütunlu şablonla gerçek eldeki stoklar tek seferde yüklenir.
- **Açıklanabilirlik ve denetim:** segment hataları, artık normalliği, SHAP özellik önemi, bağımsız denetim raporları.

## Sonuçlar özeti

Tüm sayılar `results/` altındaki CSV dosyalarından alınmıştır; ayrıntı ve sınırlamalar
[reports/model_raporu.md](reports/model_raporu.md) içindedir. Seçimlerin tamamı doğrulama döneminde yapılmış,
nihai model test döneminde (17 origin, 100 ürün) bir kez çalıştırılmıştır. Random Forest, XGBoost ve tek başına LightGBM
sonradan, yalnızca karşılaştırma için aynı test döneminde değerlendirilmiştir; panelin modeli bu sonuca göre değiştirilmemiştir.

### Nokta tahmin (test, 17 origin)

| Model | WAPE | WAPE_4w | Bias |
|---|---:|---:|---:|
| **lgbm_ens** (LightGBM topluluğu) | **52.86** | **37.74** | 0.862 |
| mmed_8 (son 8 hafta medyanı) | 53.38 | 41.83 | 0.730 |
| croston_sba | 54.03 | 39.42 | 0.833 |
| ma_13 | 55.09 | 40.41 | 0.879 |

WAPE düşük iyidir; Bias 1 yansız, 1'in altı eksik tahmin demektir. WAPE_4w, 4 haftalık toplam tahminin hatasıdır
ve stok kararı için haftalık hatadan daha ilgilidir.

**Dürüst not: %10 haftalık WAPE ölçütü sağlanmadı.** Proje ölçütü, en iyi temel yönteme göre haftalık WAPE'de en az
%10 iyileşmeydi. `lgbm_ens`, `mmed_8`'i haftalıkta yalnızca %1.0 geçiyor (-0.52 puan, Diebold-Mariano p = 0.65, anlamlı değil).
Nedeni, toptan siparişlerin yarattığı yaklaşık %50 düzeyinde bir gürültü tabanıdır: güçlü temel yöntemler bile bu tabanı
pek aşamaz. Model, 4 haftalık toplamda `mmed_8`'e göre %9.8 daha iyidir (p = 0.0003, 16/17 origin'de kazanç), ancak
testteki en iyi WAPE_4w temel yöntemi `croston_sba`'ya karşı fark anlamlı değildir (p = 0.35).

### Makine öğrenmesi modellerinin karşılaştırması (test, 17 origin)

Random Forest, XGBoost ve LightGBM aynı öznitelikler, aynı hedef ve aynı origin'lerle karşılaştırıldı. Ayarları önceden sabitti.

| Model | MAE | RMSE | MAPE (%) | WAPE (%) | WAPE_4w (%) | Bias |
|---|---:|---:|---:|---:|---:|---:|
| lgbm (tek başına LightGBM) | 96.70 | 214.32 | 103.27 | 51.19 | 36.58 | 0.803 |
| xgboost | 98.76 | 216.89 | 112.99 | 52.28 | 38.07 | 0.811 |
| **lgbm_ens** (paneldeki model) | 99.86 | 215.05 | 112.08 | 52.86 | 37.74 | 0.862 |
| mmed_8 (en iyi temel yöntem) | 100.84 | 226.85 | 94.36 | 53.38 | 41.83 | 0.730 |
| random_forest | 104.75 | 210.41 | 159.17 | 55.46 | 38.01 | 0.978 |

- **Panel neden `lgbm_ens` kullanıyor?** Model doğrulama dönemine göre seçildi ve orada `lgbm_ens` öndeydi (WAPE 49.83; `lgbm` 50.34,
  `xgboost` 51.14, `random_forest` 54.34). `lgbm` testte biraz daha iyi çıktı, ancak test sonucuna bakarak model değiştirmek
  test dönemini geçersiz kılardı.
- **MAPE nasıl okunmalı?** Satışı sıfır olan haftalarda tanımsızdır, bu satırlar (testte %1.3) hesaba katılmaz. Az satan haftalardaki küçük
  farkları büyüttüğü ve eksik tahmini ödüllendirdiği için yüksek çıkar; bu yüzden ek ölçüt olarak verilir, model seçiminde kullanılmaz.
- "Model başarısı" sekmesindeki 13 model: 9 temel yöntem, `lgbm`, `xgboost`, `random_forest` ve `lgbm_ens`. `ses` ve `ma_13` için MAPE hesaplanmamıştır.

Tüm değerler: `results/ml_karsilastirma_validation.csv` ve `results/ml_karsilastirma_test.csv`.

### Aralık tahmini (kantil, test)

| Düzey | Nominal | Gerçekleşen kapsama | Göreli genişlik |
|---|---:|---:|---:|
| Haftalık | %80 | 0.788 | 1.55 |
| Haftalık | %90 | 0.890 | 2.25 |
| 2 haftalık toplam | %80 | 0.790 | 1.28 |
| 4 haftalık toplam | %80 | 0.772 | 1.15 |

Sınırlama: artıklar ürünler arası havuzlandığı için düzenli ürünler fazla, oynak ürünler biraz az kapsanır.

### Maliyet ve stok politikası (dürüst özet)

Aynı nominal %95 hedefte kantil politikası, nokta+normal politikaya göre toplam maliyeti yaklaşık %20 düşürür
(23,452 ve 29,466), ancak bu **bedava bir kazanç değildir**: esas olarak daha çok stok tutar (ortalama 479 ve 325 adet) ve
hedefine gerçekten ulaşır (döngü hizmet düzeyi 0.945 ve 0.891, dolum oranı 0.956 ve 0.928; nokta+normal, modelin eksik tahmin yanlılığı yüzünden hedefin altında kalır).
Aynı stokta iki politika eşit ya da nokta+normal biraz iyidir; her politikanın kendi maliyet-optimal hizmet düzeyinde sabit
tedarikte fark ±%6 içindedir, rastgele 1-2 hafta tedarikte kantil politikası yaklaşık %12 daha ucuzdur. Yani kantil politikasının
değeri **kalibrasyonda** (söz verilen hizmet düzeyi gerçekten sağlanır) ve **tedarik süresi belirsizliğine dayanıklılıktadır**;
sonuçlar maliyet parametrelerine duyarlıdır. "%20 daha ucuz" tek başına alıntılanmamalıdır.
Ayrıntı: [reports/denetim_raporu_2.md](reports/denetim_raporu_2.md).

Kontrol seti: aynı yöntemin başka bir veri setinde (Kaggle Store Item) genelleme kontrolü
[reports/kontrol_seti_raporu.md](reports/kontrol_seti_raporu.md) içindedir (Sprint 8).

## Nasıl çalışır?

```mermaid
flowchart LR
  A[Ham veri<br/>UCI Online Retail II] --> B[Etiketleme ve temizleme]
  B --> C[Haftalık ürün x hafta tablosu]
  C --> D[9 baseline + LightGBM topluluğu<br/>karşılaştırma: Random Forest, XGBoost]
  D --> E[Kayan başlangıçlı doğrulama<br/>29 doğrulama + 17 test origin]
  E --> F[Kantil tahmin<br/>artık yöntemi]
  F --> G[Stok politikası ve simülasyon]
  G --> H[Streamlit arayüzü]
```

1. **Etiketleme ve temizleme** (`src/data/clean.py`): her satıra `duplicate`, `non_product`, `cancel`, `adjustment` ya da `sale`
   etiketi verilir; iptaller aynı müşteri + ürün + tam miktar kuralıyla satışlarla eşleştirilir; toptan kalem etiketi analiz içindir.
   Otomatik veri kalitesi raporu üretilir ([reports/veri_kalitesi.md](reports/veri_kalitesi.md)).
2. **Haftalık tablo:** United Kingdom satışları, aktif hafta payı >= 0.8 olan ürünlerden sipariş sıklığına göre ilk 100 ürün;
   2009-12-07 ile 2011-11-28 arası 104 tam hafta (10,400 satır).
3. **Modeller** (`src/models/`): 9 temel yöntem (naive, mevsimsel naive, MA, medyan, SES, Croston-SBA, mevsimsel MA) ve doğrudan çok
   ufuklu global LightGBM; nihai `lgbm_ens` = 0.6 LightGBM (5 tohum) + 0.2 `mmed_8` + 0.2 `seasonal_ma_8`.
   Random Forest ve XGBoost yalnızca karşılaştırma içindir (`src/ml_karsilastirma.py`).
4. **Kayan başlangıçlı (rolling-origin) doğrulama** (`src/evaluation/`): haftalık adım, 4 hafta ufuk; her origin'de yalnızca o güne kadarki veri kullanılır.
5. **Kantil tahmin** (`src/models/quantile.py`): ölçekli artıklardan q05-q95; yöntem seçimi doğrulamada yapılır.
6. **Stok politikası ve simülasyon** (`src/inventory/`): güvenlik stoku, yeniden sipariş noktası, hedef stok; Monte Carlo stok simülasyonu ve maliyet karşılaştırması.
7. **Arayüz** (`app/streamlit_app.py`, hesaplama mantığı `src/ui/logic.py`).

Temel tasarım kararları:

- **Haftalık hedef:** günlük hedefte kapalı günler ve Noel için özel ayar gerekiyordu; haftalık hedef (pzt-paz) bunu ortadan kaldırır.
- **Ürün seçimi sipariş sıklığına göre:** toplam adede göre seçim toptan sipariş ürünlerini öne çıkarıyordu.
- **Doğrulama ve test disiplini:** model ve topluluk seçimi yalnızca doğrulama origin'lerinde; nihai model testi `FINAL_CONFIG` yazıldıktan sonra bir kez çalıştırılır. Sonradan eklenen modellerin test sonucu seçimi değiştirmez.
- **Dürüst karşılaştırma:** kazanç en iyi temel yönteme göre raporlanır, ana ölçütler WAPE, MASE, Bias ve WAPE_4w'dir. MAE, RMSE ve MAPE karşılaştırma için ayrıca verilir.

## Kurulum ve çalıştırma

### En kolay yol: çift tıkla

Terminal bilgisi gerekmez. Python 3.11+ kurulu olması yeterlidir.

| Sistem | Ne yapmalı |
|---|---|
| Windows | `Baslat.bat` dosyasına çift tıklayın |
| macOS | `Baslat.command` dosyasına çift tıklayın. İlk seferde Gatekeeper uyarı verirse sağ tık → **Aç** deyin (veya terminalde `chmod +x Baslat.command baslat.sh`) |
| Linux | Terminalde `./baslat.sh` |

- **İlk çalıştırma:** sanal ortam (`.venv`) kurulur ve paketler yüklenir (5-10 dk), ardından veri indirilip hazırlanır (~1 dk, internet gerekir). Sonra tarayıcı otomatik olarak `http://localhost:8501` adresinde açılır.
- **Sonraki çalıştırmalar:** kurulum ve veri adımları atlanır, uygulama birkaç saniyede açılır. `requirements.txt` değişirse paketler yeniden kurulur.
- **Durdurmak için:** açılan siyah (terminal) pencereyi kapatın (veya `Ctrl+C`).
- **Test/CI anahtarı:** `BASLAT_NO_RUN=1` ortam değişkeni kurulum ve veri adımlarını yapar ama uygulamayı başlatmaz.

Aşağıdaki adımlar elle kurulum içindir.

### Gereksinimler

- Python 3.11 veya üzeri (CI 3.11 kullanır)
- git
- İnternet bağlantısı (yalnızca veri indirmek için; `make demo` internetsiz çalışır)
- `make` isteğe bağlıdır; Windows'ta yoksa aşağıdaki tabloda her hedefin `python -m` karşılığı vardır.

### 1. Depoyu klonlayın

```bash
git clone https://github.com/<kullanici>/stok-talep-tahmin.git
cd stok-talep-tahmin
```

### 2. Sanal ortam ve bağımlılıklar

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # ya da: make install
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # betik çalıştırma engellenirse: Set-ExecutionPolicy -Scope Process RemoteSigned
pip install -r requirements.txt
```

### 3. Veriyi indirin ve hazırlayın

```bash
make data
# make yoksa:
python -m src.data.download
python -m src.data.clean
```

`download` UCI zip dosyasını indirir, `data/raw/online_retail_II.xlsx` olarak açar ve parquet'e çevirir (Excel okuma yavaştır, bir kez yapılır).
`clean` satırları etiketler, haftalık tabloyu (`data/processed/weekly.parquet`, `items.parquet`) ve `reports/veri_kalitesi.md` dosyasını üretir.

**Elle indirme (otomatik indirme çalışmazsa):** <https://archive.ics.uci.edu/dataset/502/online+retail+ii> sayfasından zip dosyasını indirin,
içindeki `online_retail_II.xlsx` dosyasını `data/raw/` klasörüne koyun, sonra `python -m src.data.download` (xlsx varsa indirmeyi atlar)
ve `python -m src.data.clean` komutlarını çalıştırın.

### 4. Tam akışı çalıştırın

```bash
make run          # python -m src.pipeline
make forecast     # python -m src.pipeline --forecast
```

`make run` veri adımlarını (dosyalar varsa atlanır), baseline'ları, nihai model testini, kantil aşamalarını ve stok simülasyonunu çalıştırır.
`make forecast`, modeli tüm haftalarla eğitip sonraki 4 hafta için `results/forecast_next_4w.csv` dosyasını yazar; arayüz bu dosyayı okur.

Makine öğrenmesi karşılaştırmasının ayrı bir make hedefi yoktur ve `make run` içinde çalışmaz:

```bash
python -m src.ml_karsilastirma          # gerçek veri; önce make data
python -m src.ml_karsilastirma --demo   # internetsiz, sentetik veri; sonuç dosyası yazmaz
```

### Make hedefleri

| Hedef | Ne yapar | Make'siz karşılığı |
|---|---|---|
| `install` | Bağımlılıkları kurar | `pip install -r requirements.txt` |
| `data` | UCI verisini indirir, temizler, haftalık tabloyu ve kalite raporunu üretir | `python -m src.data.download` ve `python -m src.data.clean` |
| `baselines` | 9 temel yöntemi doğrulama ve testte değerlendirir | `python -m src.evaluate_baselines` |
| `validate` | Model deneyleri ve topluluk seçimi (yalnızca doğrulama) | `python -m src.train_model --stage validation` |
| `test-stage` | Nihai modeli test döneminde bir kez çalıştırır, şekilleri çizer | `python -m src.train_model --stage test` |
| `quantile` | Kantil tahminleri (doğrulama ve test) ve stok simülasyonu/maliyet tablosu | `python -m src.models.quantile --stage validation`, `... --stage test`, `python -m src.inventory.simulate` |
| `analysis` | Segment hataları, artık normalliği, SHAP | `python -m src.analysis` |
| `store-item` | Kaggle Store Item kontrol seti değerlendirmesi (veri elle indirilmeli) | `python -m src.evaluate_store_item --stores 1 2 3` (500 seri için `--stores` olmadan, ~16 dk) |
| `run` | Uçtan uca akış (veri, baseline, model testi, kantil, simülasyon) | `python -m src.pipeline` |
| `forecast` | Sonraki 4 hafta tahmini ve sipariş önerisi | `python -m src.pipeline --forecast` |
| `app` | Streamlit arayüzünü başlatır | `streamlit run app/streamlit_app.py` |
| `test` | pytest | `python -m pytest -q` |
| `lint` | ruff | `ruff check src app tests` |
| `demo` | İnternetsiz, sentetik veriyle hızlı akış | `python -m src.pipeline --demo` |

`make all` = `run` + `forecast` + `test`.

### İnternetsiz demo

```bash
make demo         # python -m src.pipeline --demo
```

Sentetik haftalık veriyle (az ağaç, tek tohum) tüm akışı geçici bir `results_demo` klasöründe çalıştırır ve özet tabloyu yazdırır.
Gerçek sonuçları ve `results/` klasörünü değiştirmez; hızlı doğrulama içindir, gerçek sayılar üretmez.

### Arayüzü başlatma ve kullanma

Arayüz `data/processed/weekly.parquet`, `data/processed/items.parquet` (`make data`) ve `results/forecast_next_4w.csv` (depoda hazır; `make forecast` ile yenilenir) dosyalarını okur.

```bash
streamlit run app/streamlit_app.py     # ya da: make app
```

Tarayıcıda <http://localhost:8501> adresini açın.

1. Sol panelde **Ürün ara / seç** ile ürünü seçin.
2. **Eldeki stok** alanına eldeki adedi girin.
3. **Hizmet düzeyi** (%90 / %95 / %99) ve **Tedarik süresi** (1 veya 2 hafta) seçin.
4. Sipariş fişi "bu hafta kaç adet sipariş et" sonucunu, sağdaki kartlar hedef stok, güvenlik stoku ve stoksuz kalma olasılığını gösterir; grafikler 4 haftalık tahmini ve stok seyrini aralık bantlarıyla gösterir.
5. **Sipariş listesi** sekmesinde tüm ürünlerin tablosu vardır; **Sipariş listesini indir** ile CSV alınır.
6. **Veri yükle** sekmesinde **Stok şablonunu indir** ile şablonu alın (`item_id,on_hand`), eldeki stokları doldurup **CSV yükle** ile yükleyin; liste ve yan panel buna göre güncellenir. Listede olmayan ürünler için 0 varsayılır. `1240`, `1.240` ve `"1,240"` kabul edilir; virgüllü ondalık reddedilir.
7. **Model başarısı** sekmesi 13 modelin test sonuçlarını grafik ve tabloyla (MAE, RMSE, MAPE, WAPE, WAPE_4w, Bias, MASE) gösterir.
8. **Senaryolar** sekmesinde seçili ürün için az ve fazla stok miktarlarını değiştirip sonuçları karşılaştırın.

### Kaggle Store Item kontrol seti

Yöntemin başka bir veri setinde genelleme kontrolüdür (Sprint 8). Veri depoya konmaz ve otomatik indirilmez; elle indirin:

1. Kaggle "Store Item Demand Forecasting Challenge" yarışma sayfasından (kuralları kabul ederek) ya da herkese açık bir yansıdan `train.csv` dosyasını indirin.
2. Dosyayı `data/raw/store_item/train.csv` olarak yerleştirin (`data/raw/*` git dışıdır).
3. Çalıştırın:

```bash
make store-item                       # python -m src.evaluate_store_item --stores 1 2 3
```

Sonuçlar `results/store_item_*.csv`, şekiller `reports/figures/kontrol_seti_*.png`, yorum [reports/kontrol_seti_raporu.md](reports/kontrol_seti_raporu.md) içindedir.

**Gizli anahtarları asla commit etmeyin.** Kaggle API kullanırsanız anahtarı `KAGGLE_API_TOKEN` ortam değişkeninde ya da `~/.kaggle/kaggle.json`
dosyasında tutun. `kaggle.json`, `.env` ve `.streamlit/secrets.toml` `.gitignore` içindedir. Projedeki kod Kaggle API'sine ihtiyaç duymaz.

### Yaklaşık süreler ve çıktılar

Süreler makineye bağlıdır, yaklaşık değerlerdir. Denetim raporuna göre test aşaması yaklaşık 40 sn, doğrulama aşaması yaklaşık 40 sn sürdü;
xlsx'ten parquet'e ilk dönüşüm (`make data`) birkaç dakika sürebilir; `make demo` birkaç dakikadan kısadır. `make run` toplam süreyi sonda yazdırır.

| Çıktı | Üreten hedef |
|---|---|
| `data/processed/weekly.parquet`, `items.parquet`, `reports/veri_kalitesi.md` | `data` |
| `results/baselines_{validation,test}.csv` | `baselines` |
| `results/model_experiments.csv`, `model_comparison_validation.csv` | `validate` |
| `results/model_comparison_test.csv`, `by_h_test.csv`, `feature_importance_test.csv`, `reports/figures/*.png` | `test-stage`, `run` |
| `results/ml_karsilastirma_{validation,test}.csv` | `python -m src.ml_karsilastirma` |
| `results/quantile_{validation,test}.csv`, `stok_maliyet.csv`, `stok_simulasyonu.csv`, `mc_params.json` | `quantile`, `run` |
| `results/segment_metrics.csv`, `residual_normality.csv`, `shap_importance.csv` | `analysis` |
| `results/forecast_next_4w.csv` | `forecast` |
| `results/store_item_*.csv`, `reports/figures/kontrol_seti_*.png` | `store-item` |

`*.parquet` tahmin dosyaları git dışıdır; yeniden üretilir.

## Proje yapısı

```
.github/workflows/ci.yml      CI: ruff + pytest (Python 3.11)
.streamlit/config.toml        Streamlit ayarları
Makefile                      make hedefleri
configs/config.yaml           Tüm parametreler (veri, dönemler, stok, maliyet)
pytest.ini, ruff.toml         Test ve lint ayarları
requirements.txt              Bağımlılıklar
app/
  streamlit_app.py            Karar destek ekranı (Depo Etiketi)
  theme.css                   Ekran teması
src/
  config.py                   Yapılandırma yükleyici
  pipeline.py                 Uçtan uca akış (--forecast, --demo)
  data/
    download.py               UCI verisini indirir, parquet'e çevirir
    clean.py                  Etiketleme, haftalık tablo, kalite raporu
    demo.py                   Sentetik demo verisi
    store_item.py             Kaggle Store Item veri yükleyici
  features/weekly.py          Çok ufuklu öznitelik üretimi
  models/
    baselines.py              9 temel yöntem
    gbm.py                    LightGBM, FINAL_CONFIG, topluluk
    quantile.py               Kantil tahminler (artık yöntemi)
  evaluation/
    metrics.py                MAE, RMSE, MAPE, WAPE, MASE, Bias, WAPE_4w
    backtest.py               Rolling-origin değerlendirme
  inventory/
    policy.py                 Güvenlik stoku, yeniden sipariş noktası, hedef stok
    simulate.py               Stok simülasyonu ve maliyet tablosu
  ui/logic.py                 Arayüzün hesaplama mantığı
  evaluate_baselines.py       Baseline değerlendirmesi
  evaluate_store_item.py      Kontrol seti değerlendirmesi
  train_model.py              Model deneyleri, doğrulama, test
  ml_karsilastirma.py         Random Forest, XGBoost, LightGBM karşılaştırması (MAPE dahil)
  analysis.py                 Segment, artık normalliği, SHAP
  make_figures.py             Rapor şekilleri
tests/                        pytest (analiz, uygulama, veri, değerlendirme, stok, model, ML karşılaştırması, akış, kantil, store_item)
results/                      CSV çıktılar (parquet tahminler git dışı)
reports/
  model_raporu.md             Ana rapor
  analiz_raporu.md            Segment, artık, SHAP
  veri_kalitesi.md            Otomatik veri kalitesi raporu
  denetim_raporu.md           Bağımsız denetim 1
  denetim_raporu_2.md         Maliyet karşılaştırması denetimi
  kontrol_seti_raporu.md      Kaggle Store Item çapraz veri kontrolü
  figures/                    Rapor şekilleri
  tasarim/                    Arayüz tasarımı (sistem, felsefe, maket, ekran görüntüleri, render_mockup.py)
docs/veri_sozlugu.md          Sütun tanımları
data/                         raw/, interim/, processed/ (içerik git dışı)
```

## Raporlar ve belgeler

- [reports/model_raporu.md](reports/model_raporu.md): ana rapor (yöntem, sonuçlar, kantil tahmin, stok maliyeti, sınırlamalar, yeniden üretim)
- [reports/analiz_raporu.md](reports/analiz_raporu.md): segment hataları, artık normalliği, SHAP
- [reports/veri_kalitesi.md](reports/veri_kalitesi.md): otomatik veri kalitesi raporu
- [reports/denetim_raporu.md](reports/denetim_raporu.md): bağımsız denetim (tarihsel kayıt)
- [reports/denetim_raporu_2.md](reports/denetim_raporu_2.md): maliyet karşılaştırmasının duyarlılık denetimi
- [reports/kontrol_seti_raporu.md](reports/kontrol_seti_raporu.md): Kaggle Store Item çapraz veri kontrolü (Sprint 8)
- [reports/tasarim/tasarim_sistemi.md](reports/tasarim/tasarim_sistemi.md) ve [tasarim_felsefesi.md](reports/tasarim/tasarim_felsefesi.md): arayüz tasarımı
- [docs/veri_sozlugu.md](docs/veri_sozlugu.md): ham, etiketli, ürün ve haftalık tabloların sütun tanımları

## Ekip

Ekip üyelerinin isimleri depoda tutulmaz; roller:

| Rol | Sorumluluk |
|---|---|
| Öğrenci 1 (Ö1) | Veri seti, literatür, temizleme |
| Öğrenci 2 (Ö2) | Baseline ve zaman serisi deneyleri |
| Öğrenci 3 (Ö3) | ML modelleri ve stok kuralları |
| Öğrenci 4 (Ö4) | Arayüz, entegrasyon ve test |

### Çalışma kuralları

- Her iş bir Issue, ardından `feat/<ad>` dalı, Pull Request, 1 onay ve `main` akışıyla ilerler.
- CI her PR'da `ruff check src app tests` ve `pytest` çalıştırır; ikisi de geçmeden birleştirilmez.
- Model seçimi yalnızca doğrulama döneminde yapılır; test sonucuna bakılarak model değiştirilmez.

## Veri kaynakları ve lisans notları

- **UCI Online Retail II:** <https://archive.ics.uci.edu/dataset/502/online+retail+ii>. Veri seti UCI sayfasında CC BY 4.0 lisansıyla yayımlanmıştır; kullanmadan önce
  UCI veri seti sayfasındaki lisans koşullarına bakın ve kaynağı belirtin. Ham veri bu depoya dahil değildir (`data/raw/` git dışı).
- **Kaggle Store Item Demand Forecasting:** veri Kaggle yarışma kurallarına tabidir; yeniden dağıtılmaz, depoya konmaz, yalnızca kontrol seti için yerelde kullanılır.
- Kod ve raporlar eğitim amaçlıdır; sonuçlar tek veri seti, tek ülke ve tek test penceresi için geçerlidir, genelleme iddiası yoktur.
