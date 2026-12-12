"""Arayüzün saf iş mantığı: sayı biçimi, hedef stok hesabı, sipariş listesi ve CSV doğrulama."""

import io
import re
from collections.abc import Collection, Mapping

import numpy as np
import pandas as pd

from src.inventory.policy import recommend

REQUIRED_COLUMNS = ("item_id", "on_hand")


def tr_int(x: float) -> str:
    """Tam sayıyı Türkçe binlik ayracıyla yazar: 1240 -> '1.240'."""
    return f"{round(float(x)):,}".replace(",", ".")


def tr_pct(p: float) -> str:
    """Olasılığı (0-1) yüzde olarak yazar: 0.123 -> '%12'."""
    return f"%{round(100 * float(p))}"


def risk_label(p: float) -> str:
    """Stoksuz kalma olasılığı için renkten bağımsız metin etiketi."""
    return "Düşük risk" if p < 0.05 else "Orta risk" if p < 0.20 else "Yüksek risk"


def quantile_suffix(lead_weeks: int) -> str | None:
    """Tedarik süresine karşılık gelen tahmin dosyası sütun soneki: 1 hf -> '', 2 hf -> '_l2', diğeri -> None."""
    return {1: "", 2: "_l2"}.get(lead_weeks)


def has_quantile_targets(row: Mapping, service_pct: int, lead_weeks: int) -> bool:
    """Tahmin dosyasında bu hizmet düzeyi ve tedarik süresi için kuantil tabanlı hedef sütunları var mı?"""
    suf = quantile_suffix(lead_weeks)
    return suf is not None and f"order_up_to_{service_pct}{suf}" in row and f"safety_stock_{service_pct}{suf}" in row


def targets(row: Mapping, service_pct: int, lead_weeks: int, inv: Mapping) -> tuple[float, float]:
    """(hedef stok, güvenlik stoku) döndürür.

    Tahmin dosyasında kuantil tabanlı sütunlar varsa (1 hf: koruma süresi 2 hf toplam talep; 2 hf: 3 hf toplam talep)
    onlar kullanılır. Sütunlar yoksa normal yaklaşımlı `recommend` ile yeniden hesaplanır (arayüz bunu bildirir).
    """
    if has_quantile_targets(row, service_pct, lead_weeks):
        suf = quantile_suffix(lead_weeks)
        return float(row[f"order_up_to_{service_pct}{suf}"]), float(row[f"safety_stock_{service_pct}{suf}"])
    fw = np.array([row[f"forecast_w{h}"] for h in range(1, 5)], dtype=float)
    r = recommend(fw, float(row["residual_std_week"]), 0.0, 7 * lead_weeks, inv["review_period_days"], service_pct / 100)
    return r.order_up_to, r.safety_stock


_PLAIN = re.compile(r"-?\d+")
_PLAIN_DEC = re.compile(r"-?\d+\.\d{1,2}")  # 5.5 (nokta + 1-2 hane: binlik ayracı olamaz)
_TR_THOUSANDS = re.compile(r"-?[1-9]\d{0,2}(\.\d{3})+")  # 1.240, 12.345.678
_EN_THOUSANDS = re.compile(r"-?[1-9]\d{0,2}(,\d{3})+")  # 1,240
_NUMBER_LIKE = re.compile(r"-?[\d.,]+")


def parse_on_hand(text: str) -> tuple[float | None, str]:
    """Eldeki stok metnini sayıya çevirir. Dönüş: (değer, durum); durum 'ok', 'not_number' ya da 'ambiguous'.

    Kabul: '1240', '1.240' (Türkçe binlik), '1,240' (İngilizce binlik), '5.5' (nokta + 1-2 ondalık hane).
    Belirsiz (reddedilir): '1,5' ya da '1,24' (virgüllü ondalık), '1.240,5', '1,240.5' (karışık ayraç), '1.2405',
    '0.500', '1.24.0' gibi biçimler. Sayı olmayan ya da boş değer 'not_number' olur.
    """
    t = re.sub(r"\s", "", str(text))
    if not _NUMBER_LIKE.fullmatch(t):
        return None, "not_number"
    if _PLAIN.fullmatch(t) or _PLAIN_DEC.fullmatch(t):
        return float(t), "ok"
    if _TR_THOUSANDS.fullmatch(t):
        return float(t.replace(".", "")), "ok"
    if _EN_THOUSANDS.fullmatch(t):
        return float(t.replace(",", "")), "ok"
    return None, "ambiguous"


def build_order_table(
    fc: pd.DataFrame, on_hand: Mapping[str, float], service_pct: int, lead_weeks: int, inv: Mapping
) -> pd.DataFrame:
    """Tüm ürünler için sipariş listesi; eldeki stok verilmeyen ürün için 0 varsayılır. Sipariş adedine göre azalan sıralı."""
    rows = []
    for r in fc.to_dict("records"):
        s, ss = targets(r, service_pct, lead_weeks, inv)
        oh = float(on_hand.get(r["item_id"], 0.0))
        rows.append(
            {
                "Kod": r["item_id"],
                "Ürün": r["description"],
                "Hedef stok": round(s),
                "Güvenlik stoku": round(ss),
                "Eldeki stok": round(oh),
                "Sipariş at": round(max(0.0, s - oh)),
            }
        )
    return pd.DataFrame(rows).sort_values("Sipariş at", ascending=False, kind="stable").reset_index(drop=True)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Excel'in Türkçe karakterleri doğru açması için UTF-8 BOM'lu CSV."""
    return df.to_csv(index=False).encode("utf-8-sig")


def validate_upload(raw: bytes | str, known_ids: Collection[str]) -> tuple[dict[str, float] | None, list[str]]:
    """Yüklenen stok CSV'sini doğrular. Dönüş: ({ürün: eldeki stok} ya da None, Türkçe hata listesi).

    Kontroller: okunabilirlik, zorunlu sütunlar (item_id, on_hand), boş dosya, tekrar eden kod, bilinmeyen kod,
    sayı olmayan / boş / belirsiz biçimli değer (bkz. `parse_on_hand`) ve negatif değer. Hata varsa sonuç None olur.
    """
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    try:
        df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    except Exception:  # noqa: BLE001 - boş ya da bozuk dosya
        return None, ["Dosya okunamadı. Şablonu indirip aynı biçimde (virgülle ayrılmış, UTF-8) kaydedin."]
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, [f"Eksik sütun: {', '.join(missing)}. Dosyada `item_id` ve `on_hand` sütunları olmalı."]
    if df.empty:
        return None, ["Dosyada hiç satır yok. Şablonu indirip eldeki stokları doldurun."]
    errors: list[str] = []
    ids = df["item_id"].str.strip().str.upper()
    line = pd.Series(df.index + 2, index=df.index)  # başlık 1. satır
    known = {str(k).upper() for k in known_ids}
    empty_id = ids == ""
    if empty_id.any():
        errors.append("Ürün kodu boş olan satırlar: " + _head(line[empty_id]))
    dup = ids.duplicated(keep=False) & ~empty_id
    if dup.any():
        errors.append("Tekrar eden ürün kodları: " + _head(ids[dup].drop_duplicates()))
    unknown = ~ids.isin(known) & ~empty_id
    if unknown.any():
        errors.append("Tanınmayan ürün kodları: " + _head(ids[unknown].drop_duplicates()))
    parsed = df["on_hand"].map(parse_on_hand)
    vals = pd.Series([v if v is not None else np.nan for v, _ in parsed], index=df.index, dtype=float)
    status = pd.Series([st for _, st in parsed], index=df.index)
    bad = status == "not_number"
    if bad.any():
        errors.append("`on_hand` değeri sayı olmayan veya boş satırlar (satır no): " + _head(line[bad]))
    amb = status == "ambiguous"
    if amb.any():
        errors.append(
            "`on_hand` değeri belirsiz biçimde yazılmış satırlar (satır no): " + _head(line[amb])
            + ". Adedi tam sayı olarak yazın: 1240, 1.240 veya 1,240 (virgüllü ondalık ya da karışık ayraç kabul edilmez)."
        )
    neg = vals < 0
    if neg.any():
        errors.append("`on_hand` değeri negatif olan ürünler: " + _head(ids[neg]))
    if errors:
        return None, errors
    return dict(zip(ids, vals.astype(float))), []


def _head(values: pd.Series, n: int = 8) -> str:
    """İlk n değeri virgülle birleştirir, fazlasını '… (+k)' olarak belirtir."""
    items = [str(v) for v in values]
    s = ", ".join(items[:n])
    return s + (f" … (+{len(items) - n})" if len(items) > n else "")
