"""Başlatıcı dosyalarının varlığını ve temel içeriğini denetler."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ["Baslat.bat", "Baslat.command", "baslat.sh"]


def _metin(ad: str) -> str:
    return (ROOT / ad).read_text(encoding="utf-8")


def test_dosyalar_var():
    for ad in SCRIPTS:
        assert (ROOT / ad).is_file(), ad


def test_gitattributes_satir_sonlari():
    ga = _metin(".gitattributes")
    assert "*.bat text eol=crlf" in ga
    assert "*.sh text eol=lf" in ga
    assert "*.command text eol=lf" in ga


def test_streamlit_ve_test_anahtari():
    for ad in ("Baslat.bat", "baslat.sh"):
        t = _metin(ad)
        assert "streamlit run app" in t, ad
        assert "BASLAT_NO_RUN" in t, ad
    assert "baslat.sh" in _metin("Baslat.command")


def test_streamlit_headless_degil():
    assert "headless = true" not in _metin(".streamlit/config.toml")
