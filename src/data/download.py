"""Ham veriyi (UCI Online Retail II) indirir ve parquet'e çevirir.

Kullanım:
    python -m src.data.download
"""
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_config

SAYFALAR = ["Year 2009-2010", "Year 2010-2011"]


def download_raw(cfg: dict) -> Path:
    """Zip dosyasını indirir, xlsx'i data/raw altına açar. Dosya varsa atlar."""
    xlsx = ROOT / cfg["data"]["raw_xlsx"]
    if xlsx.exists():
        return xlsx
    xlsx.parent.mkdir(parents=True, exist_ok=True)
    zip_yolu = xlsx.parent / "online_retail_ii.zip"
    urllib.request.urlretrieve(cfg["data"]["zip_url"], zip_yolu)
    with zipfile.ZipFile(zip_yolu) as z:
        ad = next(n for n in z.namelist() if n.lower().endswith(".xlsx"))
        with z.open(ad) as src, open(xlsx, "wb") as dst:
            dst.write(src.read())
    zip_yolu.unlink()
    return xlsx


def xlsx_to_parquet(cfg: dict, force: bool = False) -> Path:
    """İki sayfayı okuyup birleştirir ve parquet olarak yazar (yavaş adım, bir kez)."""
    xlsx = ROOT / cfg["data"]["raw_xlsx"]
    out = ROOT / cfg["data"]["raw_parquet"]
    if out.exists() and not force:
        return out
    dtypes = {"Invoice": str, "StockCode": str, "Description": str, "Customer ID": "Int64"}
    parcalar = []
    for sayfa in SAYFALAR:
        df = pd.read_excel(xlsx, sheet_name=sayfa, dtype=dtypes)
        df["sheet"] = sayfa
        parcalar.append(df)
    raw = pd.concat(parcalar, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(out, index=False)
    return out


if __name__ == "__main__":
    cfg = load_config()
    print(download_raw(cfg))
    print(xlsx_to_parquet(cfg))
