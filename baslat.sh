#!/usr/bin/env bash
# Stok Talep Tahmin - tek tıkla başlatıcı (Linux / macOS)
# Test/CI anahtarı: BASLAT_NO_RUN=1 ise kurulum yapılır ama Streamlit başlatılmaz.
set -u
cd "$(dirname "$0")" || exit 1

bekle() { if [ -t 0 ] && [ -z "${BASLAT_NO_RUN:-}" ]; then read -r -p "Kapatmak için Enter'a basın..." _; fi; }
hata() { echo; echo "HATA: $1"; bekle; exit 1; }

echo "=== Stok Talep Tahmin ==="

if command -v python3 >/dev/null 2>&1; then PY=python3; elif command -v python >/dev/null 2>&1; then PY=python; else
  hata "Python bulunamadı. https://www.python.org/downloads/ adresinden Python 3.11 veya üstünü kurun."
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || hata "Python 3.11 veya üstü gerekli."

if [ ! -x .venv/bin/python ]; then
  echo "Sanal ortam oluşturuluyor (.venv)..."
  rm -rf .venv
  "$PY" -m venv .venv || hata "Sanal ortam oluşturulamadı."
fi
VPY=.venv/bin/python

if [ ! -f .venv/req.stamp ] || ! cmp -s requirements.txt .venv/req.stamp; then
  echo "Gerekli paketler kuruluyor (ilk seferde 5-10 dakika sürebilir)..."
  "$VPY" -m pip install --upgrade pip >/dev/null 2>&1
  "$VPY" -m pip install -r requirements.txt || hata "Paket kurulumu başarısız. İnternet bağlantınızı kontrol edin."
  cp requirements.txt .venv/req.stamp
fi

if [ ! -f data/processed/weekly.parquet ] || [ ! -f data/processed/items.parquet ]; then
  echo "Veri hazırlanıyor: indirme ve dönüştürme (yaklaşık 1 dakika, internet gerekir)..."
  "$VPY" -m src.data.download || hata "Veri indirilemedi. İnternet bağlantınızı kontrol edip tekrar deneyin."
  "$VPY" -m src.data.clean || hata "Veri temizleme başarısız."
fi

if [ -n "${BASLAT_NO_RUN:-}" ]; then echo "BASLAT_NO_RUN ayarlı: uygulama başlatılmadı."; exit 0; fi

echo
echo "Uygulama açılıyor: http://localhost:8501"
echo "Kapatmak için bu pencereyi kapatın (veya Ctrl+C)."
"$VPY" -m streamlit run app/streamlit_app.py --browser.gatherUsageStats false
bekle
