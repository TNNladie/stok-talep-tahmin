"""Veri katmanı testleri: etiketleme, iptal eşleştirme, haftalık tablo."""
import pandas as pd

from src.data.clean import build_weekly, label_lines, make_demo_lines, select_items

CFG = {"data": {"country": "United Kingdom", "n_items": 2, "min_active_week_share": 0.5, "bulk_quantile": 0.99}}


def _ham(satirlar: list[tuple]) -> pd.DataFrame:
    """(invoice, kod, qty, ts, fiyat, müşteri[, ülke]) demetlerinden ham şemalı küçük tablo."""
    rows = [(r[0], r[1], f"URUN {r[1]}", r[2], pd.Timestamp(r[3]), r[4], r[5], r[6] if len(r) > 6 else "United Kingdom")
            for r in satirlar]
    kolonlar = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    df = pd.DataFrame(rows, columns=kolonlar)
    df["Customer ID"] = df["Customer ID"].astype("Int64")
    return df


def test_duplicate_ve_non_product():
    ham = _ham([
        ("1", "10001", 5, "2010-01-05 10:00", 1.0, 1),
        ("1", "10001", 5, "2010-01-05 10:00", 1.0, 1),  # birebir tekrar
        ("2", "POST", 1, "2010-01-05 11:00", 15.0, 1),
        ("3", "gift_0001_20", 1, "2010-01-05 12:00", 10.0, 1),
        ("4", "BANK CHARGES", 1, "2010-01-05 12:00", 15.0, 1),
        ("5", "10002", 2, "2010-01-05 13:00", 2.0, 2),
    ])
    lt = label_lines(ham, 0.99)["line_type"].tolist()
    assert lt == ["sale", "duplicate", "non_product", "non_product", "non_product", "sale"]


def test_adjustment_etiketi():
    ham = _ham([
        ("10", "10001", -5, "2010-01-05 10:00", 1.0, 1),   # C'siz negatif miktar
        ("11", "10001", 3, "2010-01-05 10:00", 0.0, 1),    # fiyat 0
        ("A12", "10001", 1, "2010-01-05 10:00", 4.0, 1),   # A faturası
        ("13", "10001", 3, "2010-01-05 10:00", 1.0, 1),
    ])
    out = label_lines(ham, 0.99)
    assert out["line_type"].tolist() == ["adjustment", "adjustment", "adjustment", "sale"]
    assert out["is_valid_sale"].tolist() == [False, False, False, True]


def test_iptal_bir_satisi_goturur():
    ham = _ham([
        ("1", "10001", 5, "2010-01-05 10:00", 1.0, 7),
        ("2", "10001", 5, "2010-01-06 10:00", 1.0, 7),
        ("C3", "10001", -5, "2010-01-07 10:00", 1.0, 7),
    ])
    out = label_lines(ham, 0.99)
    assert out["line_type"].tolist() == ["sale", "sale", "cancel"]
    assert out["cancelled"].tolist() == [False, True, False]  # en yakın önceki satış
    assert out["is_valid_sale"].tolist() == [True, False, False]


def test_eslesmeyen_iptal_hicbir_seyi_silmez():
    ham = _ham([
        ("1", "10001", 5, "2010-01-05 10:00", 1.0, 7),
        ("C2", "10001", -4, "2010-01-06 10:00", 1.0, 7),   # miktar tutmuyor
        ("C3", "10001", -5, "2010-01-06 10:00", 1.0, 8),   # farklı müşteri
        ("C4", "10001", -5, "2010-01-06 10:00", 1.0, None),  # müşteri yok
        ("C5", "10001", -5, "2010-01-04 10:00", 1.0, 7),   # satıştan önce
    ])
    out = label_lines(ham, 0.99)
    assert not out["cancelled"].any()
    assert out["is_valid_sale"].sum() == 1


def test_haftalik_izgara_sifir_pazartesi_ve_kismi_hafta():
    # Veri Salı 2010-01-05'ten Cuma 2010-01-29'a: tam haftalar 01-11, 01-18 (01-25 haftası Pazar'a ulaşmıyor)
    ham = _ham([
        ("1", "10001", 5, "2010-01-05 10:00", 1.0, 1),   # kısmi ilk hafta -> atılır
        ("2", "10001", 3, "2010-01-12 10:00", 2.0, 1),
        ("3", "10001", 4, "2010-01-12 11:00", 4.0, 2),
        ("4", "10002", 6, "2010-01-19 10:00", 3.0, 2),
        ("5", "10001", 9, "2010-01-27 10:00", 1.0, 2),   # kısmi son hafta -> atılır
        ("6", "10002", 1, "2010-01-29 10:00", 1.0, 2),
    ])
    lines = label_lines(ham, 0.99)
    items = pd.DataFrame({"item_id": ["10001", "10002"]})
    w = build_weekly(lines, items, CFG)
    assert list(w.columns) == ["week", "item_id", "qty", "n_orders", "n_customers", "price", "store_qty", "store_open_days"]
    assert sorted(w["week"].unique()) == [pd.Timestamp("2010-01-11"), pd.Timestamp("2010-01-18")]
    assert (w["week"].dt.weekday == 0).all()
    assert len(w) == 4
    a = w[(w["item_id"] == "10001") & (w["week"] == "2010-01-11")].iloc[0]
    assert a["qty"] == 7 and a["n_orders"] == 2 and a["n_customers"] == 2
    assert abs(a["price"] - (3 * 2 + 4 * 4) / 7) < 1e-9
    sifir = w[(w["item_id"] == "10001") & (w["week"] == "2010-01-18")].iloc[0]
    assert sifir["qty"] == 0 and sifir["price"] == a["price"]  # sıfır hafta: fiyat ileri doldurulur
    assert sifir["store_qty"] == 6 and sifir["store_open_days"] == 1
    assert w.isna().sum().sum() == 0


def test_haftalik_toplam_gecerli_satislara_esit():
    lines = label_lines(make_demo_lines(), 0.99)
    cfg = {"data": {**CFG["data"], "n_items": 3, "min_active_week_share": 0.5}}
    items = select_items(lines, cfg)
    assert len(items) == 3
    w = build_weekly(lines, items, cfg)
    haftalar = w["week"].unique()
    s = lines[lines["is_valid_sale"] & (lines["country"] == "United Kingdom") & lines["item_id"].isin(items["item_id"])]
    hafta = s["date"] - pd.to_timedelta(s["date"].dt.weekday, unit="D")
    assert w["qty"].sum() == s.loc[hafta.isin(haftalar), "qty"].sum()
    assert len(w) == len(items) * len(haftalar)
    assert items["demand_class"].isin(["smooth", "erratic", "intermittent", "lumpy"]).all()


def test_make_demo_lines_semasi():
    df = make_demo_lines()
    assert {"Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"} <= set(df.columns)
    out = label_lines(df, 0.99)
    assert {"duplicate", "non_product", "cancel", "sale"} <= set(out["line_type"])
