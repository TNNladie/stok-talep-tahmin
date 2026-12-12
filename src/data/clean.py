"""Ham fatura kalemlerini etiketler, ürün seçer ve ürün x hafta talep tablosunu üretir.

Kullanım:
    python -m src.data.clean

Akış: ham parquet -> label_lines (etiketli kalemler) -> select_items (ürün seçimi)
-> build_weekly (ürün x hafta tablosu) -> reports/veri_kalitesi.md
"""
import numpy as np
import pandas as pd

from src.config import ROOT, load_config

# Orijinal (ham) sütunlar; tekrar tespiti yalnızca bunlar üzerinden yapılır.
HAM_SUTUNLAR = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
# Rakam içermese de içermese de ürün olmayan, açıkça bilinen kodlar.
NON_PRODUCT_KODLAR = {
    "POST", "DOT", "M", "C2", "D", "S", "B", "CRUK", "PADS", "BANK CHARGES", "AMAZONFEE",
    "ADJUST", "ADJUST2", "TEST001", "TEST002",
}
LINE_TYPES = ["duplicate", "non_product", "cancel", "adjustment", "sale"]


def make_demo_lines(seed: int = 42) -> pd.DataFrame:
    """Test ve demo için ham şemada (Invoice, StockCode, ...) küçük sentetik fatura kalemleri üretir."""
    rng = np.random.default_rng(seed)
    gunler = pd.date_range("2010-01-04", periods=70, freq="D")  # Pazartesi başlar, 10 tam hafta
    urunler = ["10001", "10002", "10003", "10004"]
    fiyat = {"10001": 1.25, "10002": 2.5, "10003": 0.85, "10004": 4.95}
    satirlar = []
    fatura_no = 500000
    for gun in gunler:
        if gun.weekday() == 5:  # cumartesi kapalı
            continue
        for _ in range(rng.integers(2, 5)):
            fatura_no += 1
            musteri = int(rng.integers(12000, 12010))
            ulke = "United Kingdom" if rng.random() < 0.8 else "France"
            ts = gun + pd.Timedelta(hours=int(rng.integers(8, 17)), minutes=int(rng.integers(0, 60)))
            for kod in rng.choice(urunler, size=rng.integers(1, 4), replace=False):
                satirlar.append((str(fatura_no), kod, f"URUN {kod}", int(rng.integers(1, 13)), ts, fiyat[kod], musteri, ulke))
    df = pd.DataFrame(satirlar, columns=HAM_SUTUNLAR)
    df["Customer ID"] = df["Customer ID"].astype("Int64")
    # birkaç iptal, ürün olmayan satır ve tekrar satırı ekle
    iptal = df.iloc[[3, 10]].copy()
    iptal["Invoice"] = "C" + iptal["Invoice"]
    iptal["Quantity"] = -iptal["Quantity"]
    iptal["InvoiceDate"] = iptal["InvoiceDate"] + pd.Timedelta(days=1)
    post = df.iloc[[5]].copy()
    post["StockCode"], post["Description"], post["Quantity"], post["Price"] = "POST", "POSTAGE", 1, 18.0
    return pd.concat([df, iptal, post, df.iloc[[7]]], ignore_index=True)


def _non_product_mask(kod: pd.Series) -> pd.Series:
    """Ürün olmayan stok kodları: bilinen kod listesi, gift_/TEST öneki veya hiç rakam içermeyen kod."""
    return kod.isin(NON_PRODUCT_KODLAR) | kod.str.startswith(("GIFT_", "TEST")) | ~kod.str.contains(r"\d")


def _match_cancels(df: pd.DataFrame) -> pd.Series:
    """İptal kalemleriyle eşleşen satışları işaretler.

    Eşleşme: aynı bilinen müşteri, aynı ürün, iptal miktarı == -satış miktarı, iptal zamanı >= satış zamanı.
    Her iptal, kendinden önceki en yakın eşleşmemiş satışı götürür (bire bir; kronolojik yığın).
    """
    cancelled = pd.Series(False, index=df.index)
    sale = df["line_type"] == "sale"
    cancel = (df["line_type"] == "cancel") & df["customer_id"].notna()
    c = df[cancel]
    if c.empty:
        return cancelled
    anahtar_c = set(zip(c["customer_id"].astype(int), c["item_id"], -c["qty"]))
    s = df[sale & df["customer_id"].notna()]
    s_anahtar = list(zip(s["customer_id"].astype(int), s["item_id"], s["qty"]))
    s = s[[a in anahtar_c for a in s_anahtar]]
    s_key = pd.Series(list(zip(s["customer_id"].astype(int), s["item_id"], s["qty"])), index=s.index, dtype=object)
    c_key = pd.Series(list(zip(c["customer_id"].astype(int), c["item_id"], -c["qty"])), index=c.index, dtype=object)
    olay = pd.concat([
        pd.DataFrame({"ts": s["ts"], "tur": 0, "anahtar": s_key}),
        pd.DataFrame({"ts": c["ts"], "tur": 1, "anahtar": c_key}),
    ])
    olay["sira"] = np.arange(len(olay))
    olay = olay.sort_values(["ts", "tur", "sira"], kind="stable")
    yigin: dict[tuple, list] = {}
    for idx, tur, anahtar in zip(olay.index, olay["tur"], olay["anahtar"]):
        if tur == 0:
            yigin.setdefault(anahtar, []).append(idx)
        elif yigin.get(anahtar):
            cancelled.loc[yigin[anahtar].pop()] = True
    return cancelled


def label_lines(raw: pd.DataFrame, bulk_quantile: float | None = None) -> pd.DataFrame:
    """Ham kalemleri standart şemaya çevirir ve satır etiketlerini ekler.

    line_type öncelik sırası: duplicate > non_product > cancel > adjustment > sale.
    cancelled: iptal faturasıyla eşleşen satışlar. is_valid_sale: iptal edilmemiş satış.
    bulk_quantile verilmezse config'teki değer kullanılır.
    is_bulk: tüm dönemin ürün bazlı yüzdeliğini kullanır; YALNIZCA analiz içindir, model hedefinde kullanılmaz.
    """
    dup = raw.duplicated(subset=HAM_SUTUNLAR, keep="first").to_numpy()
    df = pd.DataFrame({
        "invoice": raw["Invoice"].astype(str).to_numpy(),
        "item_id": raw["StockCode"].astype(str).str.strip().str.upper().to_numpy(),
        "description": raw["Description"].fillna("").astype(str).str.strip().to_numpy(),
        "qty": raw["Quantity"].astype(int).to_numpy(),
        "price": raw["Price"].astype(float).to_numpy(),
        "ts": pd.to_datetime(raw["InvoiceDate"]).to_numpy(),
        "customer_id": raw["Customer ID"].astype("Int64").to_numpy(),
        "country": raw["Country"].astype(str).to_numpy(),
    })
    df["date"] = df["ts"].dt.normalize()
    df = df[["invoice", "item_id", "description", "qty", "price", "ts", "date", "customer_id", "country"]]

    cancel_inv = df["invoice"].str.startswith("C")
    adj = df["invoice"].str.startswith("A") | (df["price"] <= 0) | ((df["qty"] < 0) & ~cancel_inv)
    lt = np.select(
        [dup, _non_product_mask(df["item_id"]).to_numpy(), cancel_inv.to_numpy(), adj.to_numpy()],
        LINE_TYPES[:4], default="sale",
    )
    df["line_type"] = lt
    df["cancelled"] = _match_cancels(df)
    df["is_valid_sale"] = (df["line_type"] == "sale") & ~df["cancelled"]

    gecerli = df[df["is_valid_sale"]]
    esik = gecerli.groupby("item_id")["qty"].quantile(bulk_quantile or load_config()["data"]["bulk_quantile"])
    df["is_bulk"] = df["is_valid_sale"] & (df["qty"] > df["item_id"].map(esik)) & (df["qty"] >= 50)
    df["customer_known"] = df["customer_id"].notna()
    return df


def _full_weeks(lines: pd.DataFrame) -> pd.DatetimeIndex:
    """Pazartesi-Pazar haftası tamamen veri aralığı içinde kalan hafta başlangıçları."""
    ilk, son = lines["date"].min(), lines["date"].max()
    ilk_hafta = ilk + pd.Timedelta(days=(7 - ilk.weekday()) % 7)
    son_hafta = son - pd.Timedelta(days=(son.weekday() + 1) % 7) - pd.Timedelta(days=6)
    return pd.date_range(ilk_hafta, son_hafta, freq="7D")


def _week_start(date: pd.Series) -> pd.Series:
    return date - pd.to_timedelta(date.dt.weekday, unit="D")


def _country_sales(lines: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = lines[lines["is_valid_sale"] & (lines["country"] == cfg["data"]["country"])].copy()
    s["week"] = _week_start(s["date"])
    return s


def _demand_pattern(q: np.ndarray) -> tuple[float, float, str]:
    """Haftalık seriden ADI, sıfır olmayan talebin CV², Syntetos-Boylan sınıfı."""
    nz = np.flatnonzero(q > 0)
    if len(nz) < 2:
        return np.nan, np.nan, "lumpy"
    adi = float(np.diff(nz).mean())
    v = q[nz]
    cv2 = float((v.std() / v.mean()) ** 2)
    if adi < 1.32:
        sinif = "smooth" if cv2 < 0.49 else "erratic"
    else:
        sinif = "intermittent" if cv2 < 0.49 else "lumpy"
    return adi, cv2, sinif


def select_items(lines: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Ülke içi geçerli satışlardan, tam geçmişi olan ve düzenli satılan en sık sipariş edilen ürünleri seçer."""
    d = cfg["data"]
    weeks = _full_weeks(lines)
    s = _country_sales(lines, cfg)
    veri_ilk = lines["date"].min()
    g = s.groupby("item_id")
    items = pd.DataFrame({
        "n_invoices": g["invoice"].nunique(),
        "total_qty": g["qty"].sum(),
        "first_date": g["date"].min(),
        "last_date": g["date"].max(),
    })
    tam = s[s["week"].isin(weeks)]
    aktif = tam.groupby("item_id")["week"].nunique()
    items["active_week_share"] = (aktif / len(weeks)).reindex(items.index).fillna(0.0)
    uygun = (items["active_week_share"] >= d["min_active_week_share"]) & (items["first_date"] <= veri_ilk + pd.Timedelta(weeks=8))
    items = items[uygun].sort_values(["n_invoices", "total_qty"], ascending=False).head(d["n_items"])

    haftalik = tam[tam["item_id"].isin(items.index)].groupby(["item_id", "week"])["qty"].sum().unstack("week")
    haftalik = haftalik.reindex(index=items.index, columns=weeks).fillna(0.0)
    desen = [_demand_pattern(r) for r in haftalik.to_numpy()]
    items["adi"], items["cv2"], items["demand_class"] = zip(*desen) if desen else ([], [], [])

    sec = s[s["item_id"].isin(items.index)]
    toplam = sec.groupby("item_id")["qty"].sum()
    bulk = sec[sec["is_bulk"]].groupby("item_id")["qty"].sum().reindex(items.index).fillna(0.0)
    items["bulk_share"] = bulk / toplam.reindex(items.index)
    items["description"] = (sec[sec["description"] != ""].groupby("item_id")["description"]
                            .agg(lambda x: x.value_counts().index[0]).reindex(items.index).fillna(""))
    items = items.reset_index()
    items["rank"] = np.arange(1, len(items) + 1)
    return items[["item_id", "description", "n_invoices", "total_qty", "first_date", "last_date", "active_week_share",
                  "adi", "cv2", "demand_class", "bulk_share", "rank"]]


def build_weekly(lines: pd.DataFrame, items: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Seçili ürünler için ürün x hafta tablosu (eksik haftalar 0). Baştaki/sondaki kısmi haftalar atılır."""
    weeks = _full_weeks(lines)
    s = _country_sales(lines, cfg)
    s = s[s["week"].isin(weeks)]
    sec = s[s["item_id"].isin(items["item_id"])].copy()
    sec["gelir"] = sec["qty"] * sec["price"]
    g = sec.groupby(["item_id", "week"])
    agg = pd.DataFrame({
        "qty": g["qty"].sum().astype(float),
        "n_orders": g["invoice"].nunique(),
        "n_customers": g["customer_id"].nunique(),
        "gelir": g["gelir"].sum(),
    })
    agg["price"] = agg["gelir"] / agg["qty"]
    sira = sorted(items["item_id"])
    grid = pd.MultiIndex.from_product([sira, weeks], names=["item_id", "week"])
    w = agg.drop(columns="gelir").reindex(grid)
    w[["qty", "n_orders", "n_customers"]] = w[["qty", "n_orders", "n_customers"]].fillna(0)
    w["price"] = w.groupby(level="item_id")["price"].transform(lambda x: x.ffill().bfill())
    w = w.reset_index()
    magaza = s.groupby("week").agg(store_qty=("qty", "sum"), store_open_days=("date", "nunique"))
    w = w.merge(magaza, left_on="week", right_index=True, how="left")
    w["store_qty"] = w["store_qty"].fillna(0.0).astype(float)
    w["store_open_days"] = w["store_open_days"].fillna(0).astype(int)
    w["item_id"] = w["item_id"].astype(str)
    w[["n_orders", "n_customers"]] = w[["n_orders", "n_customers"]].astype(int)
    w["qty"] = w["qty"].astype(float)
    cols = ["week", "item_id", "qty", "n_orders", "n_customers", "price", "store_qty", "store_open_days"]
    return w[cols].sort_values(["item_id", "week"]).reset_index(drop=True)


def _rapor(lines: pd.DataFrame, items: pd.DataFrame, weekly: pd.DataFrame, cfg: dict, n_ham: int, n_sheet_dup: str) -> str:
    """Türkçe veri kalitesi raporu (markdown) üretir."""
    ulke = cfg["data"]["country"]
    lt = lines["line_type"]
    adim = []

    def ekle(ad, m):
        adim.append((ad, int(m.sum()), int(lines.loc[m, "qty"].sum())))

    tum = pd.Series(True, index=lines.index)
    ekle("Ham satırlar", tum)
    for t in LINE_TYPES:
        ekle(f"`{t}`", lt == t)
    ekle("Satış, iptal ile eşleşen (`cancelled`)", lines["cancelled"])
    ekle("Geçerli satış (`is_valid_sale`)", lines["is_valid_sale"])
    uk = lines["is_valid_sale"] & (lines["country"] == ulke)
    ekle(f"Geçerli satış, {ulke}", uk)
    sec = uk & lines["item_id"].isin(items["item_id"])
    ekle("Seçili ürünler (geçerli satış, ülke içi, tüm dönem)", sec)
    tablo = "| Adım | Satır | Birim (qty toplamı) |\n|---|---:|---:|\n" + "\n".join(
        f"| {a} | {n:,} | {u:,} |" for a, n, u in adim)

    kodlar = (lines[lt == "non_product"].groupby("item_id").agg(n=("qty", "size"), u=("qty", "sum"))
              .sort_values("n", ascending=False))
    kod_liste = ", ".join(f"`{k}` ({r.n:,})" for k, r in kodlar.iterrows())

    cancel = lines[lt == "cancel"]
    bilinen = cancel[cancel["customer_known"]]
    n_eslesen = int(lines["cancelled"].sum())
    u_eslesen = int(lines.loc[lines["cancelled"], "qty"].sum())
    u_iptal = int(-cancel["qty"].sum())
    n_eslesmeyen = len(cancel) - n_eslesen
    iptal_orani = n_eslesen / max((lt == "sale").sum(), 1)

    sinif = items["demand_class"].value_counts()
    sinif_txt = ", ".join(f"{k}: {v}" for k, v in sinif.items())
    gecerli = lines[lines["is_valid_sale"]]
    bulk_genel = gecerli.loc[gecerli["is_bulk"], "qty"].sum() / gecerli["qty"].sum()
    bulk_uk = lines.loc[uk & lines["is_bulk"], "qty"].sum() / lines.loc[uk, "qty"].sum()
    hafta = weekly.drop_duplicates("week").set_index("week")
    n_hafta = len(hafta)
    kapali = hafta[hafta["store_open_days"] <= 3]
    zirve = hafta["store_qty"].idxmax()
    zs = _country_sales(lines, cfg)
    zs = zs[zs["week"] == zirve]
    z_toplam = zs["qty"].sum()
    z_bulk = zs.loc[zs["is_bulk"], "qty"].sum() / z_toplam
    z_fatura = zs.groupby("invoice")["qty"].sum().sort_values(ascending=False)
    zirve_txt = (f"toptan (`is_bulk`) kalemlerin payı {z_bulk:.0%}; en büyük tek fatura {z_fatura.index[0]} "
                 f"({z_fatura.iloc[0]:,.0f} birim, haftanın {z_fatura.iloc[0] / z_toplam:.0%}'i)")
    musteri_yok = (~gecerli["customer_known"]).mean()
    sifir = (weekly["qty"] == 0).mean()
    kapali_txt = ", ".join(f"{d:%Y-%m-%d} ({int(r.store_open_days)} gün)" for d, r in kapali.iterrows()) or "yok"

    return f"""# Veri kalitesi raporu

Kaynak: UCI Online Retail II ({n_ham:,} ham satır). Üretim: `python -m src.data.clean`.

## Satır sayıları ve birimler (adım adım)

{tablo}

Not: satır etiketleri birbirini dışlar (öncelik: duplicate > non_product > cancel > adjustment > sale); `cancelled` ve
`is_valid_sale` `sale` satırlarının alt kümesidir. İptal ve düzeltme satırlarında birimler negatif olabilir.
Sayfalar arası tekrar: {n_sheet_dup}

## Ürün olmayan stok kodları (`non_product`)

{kod_liste}

Kural: bilinen kod listesi (POST, DOT, M, C2, D, S, B, CRUK, PADS, BANK CHARGES, AMAZONFEE, ADJUST, ADJUST2, TEST001,
TEST002), `GIFT_`/`TEST` önekli kodlar ve hiç rakam içermeyen tüm kodlar.

## İptal eşleştirme

- İptal satırı: {len(cancel):,} (müşterisi bilinen: {len(bilinen):,}); toplam {u_iptal:,} birim.
- Bir satışla eşleşen iptal: {n_eslesen:,} ({n_eslesen / max(len(cancel), 1):.1%}); etkilenen birim: {u_eslesen:,}.
- Eşleşmeyen iptal: {n_eslesmeyen:,} (müşterisiz, önceki satışı veri dışında kalan veya miktarı tam tutmayan iptaller).
- Satış satırlarının {iptal_orani:.1%}'i iptal edilmiş sayılıyor.
- Eşleşme kuralı: aynı müşteri + ürün, iptal miktarı = -satış miktarı, iptal zamanı >= satış zamanı, en yakın eşleşmemiş
  satış, bire bir.

## Seçilen ürünler

- Ülke: {ulke}; seçilen ürün sayısı: {len(items)} (hedef {cfg['data']['n_items']}).
- Seçim: aktif hafta payı >= {cfg['data']['min_active_week_share']}, ilk satış verinin ilk 8 haftasında,
  sipariş sayısına göre sıralı.
- Talep sınıfı (Syntetos-Boylan): {sinif_txt}.
- Toptan (`is_bulk`) birim payı: tüm geçerli satışlarda {bulk_genel:.2%}, {ulke} geçerli satışlarında {bulk_uk:.2%},
  seçili ürünlerde {(items['bulk_share'] * items['total_qty']).sum() / items['total_qty'].sum():.2%}.
  Etiket tüm dönemi kullanır; yalnızca analiz içindir, model hedefinde kullanılmaz.

## Zaman aralığı

- Ham veri: {lines['date'].min():%Y-%m-%d} - {lines['date'].max():%Y-%m-%d}.
- Haftalık tablo: {hafta.index.min():%Y-%m-%d} - {hafta.index.max():%Y-%m-%d}, {n_hafta} tam hafta (Pzt-Paz);
  baştaki ve sondaki kısmi haftalar atıldı. Tablo {len(weekly):,} satır ({len(items)} ürün x {n_hafta} hafta).

## Gözlemler

- Mağaza açık gün sayısı <= 3 olan haftalar: {kapali_txt}. Yılbaşı kapanışı bu haftalarda görünüyor.
- Mağaza düzeyi en yüksek haftalık hacim: {zirve:%Y-%m-%d} haftası ({hafta.loc[zirve, 'store_qty']:,.0f} birim); {zirve_txt}.
  Bu zirve büyük ölçüde tek seferlik toptan sipariş(ler)den gelir, mevsimsel bir yapı olarak yorumlanmamalıdır;
  `store_qty` tek seferlik toptan faturalara duyarlıdır.
- Geçerli satış satırlarının {musteri_yok:.1%}'inde müşteri numarası yok; `n_customers` yalnızca bilinen müşterileri sayar.
- Seçili ürün x hafta hücrelerinin {sifir:.1%}'i sıfır talep (eksik hafta sıfırla dolduruldu).
- İptallerin yalnızca {n_eslesen / max(len(cancel), 1):.1%}'i bir satışla birebir eşleşiyor; kalan iptaller satış
  tablosundan hiçbir şey düşmez.
"""


def run(cfg: dict | None = None) -> None:
    """Ham parquet'i okuyup etiketli kalemleri, ürün tablosunu, haftalık tabloyu ve raporu yazar."""
    cfg = cfg or load_config()
    d = cfg["data"]
    raw = pd.read_parquet(ROOT / d["raw_parquet"])
    n_sheet = "sayfa sütunu yok"
    if "sheet" in raw.columns:
        ilk = raw[raw["sheet"] == raw["sheet"].iloc[0]]
        son = raw[raw["sheet"] != raw["sheet"].iloc[0]]
        ort = ilk[HAM_SUTUNLAR].merge(son[HAM_SUTUNLAR].drop_duplicates(), how="inner")
        n_sheet = f"iki sayfa arasında {len(ort):,} (benzersiz) birebir aynı satır var; bunlar `duplicate` olarak etiketlenir."
    lines = label_lines(raw)
    items = select_items(lines, cfg)
    weekly = build_weekly(lines, items, cfg)
    for anahtar, df in (("lines_path", lines), ("items_path", items), ("weekly_path", weekly)):
        p = ROOT / d[anahtar]
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
    rapor = ROOT / d["quality_report"]
    rapor.parent.mkdir(parents=True, exist_ok=True)
    rapor.write_text(_rapor(lines, items, weekly, cfg, len(raw), n_sheet), encoding="utf-8")


if __name__ == "__main__":
    run()
