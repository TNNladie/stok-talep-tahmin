"""Store Item verisinin haftalık şemaya dönüşümünün testleri (gerçek veriye bağlı değildir)."""
import pandas as pd

from src.data.store_item import WEEKLY_COLUMNS, to_weekly


def _tiny() -> pd.DataFrame:
    # 2013-01-02 (Çarşamba) .. 2013-01-22 (Salı): ilk ve son hafta kısmi, 2013-01-07 ve 2013-01-14 haftaları tam
    dates = pd.date_range("2013-01-02", "2013-01-22")
    rows = []
    for store in (1, 2):
        for item in (1, 2):
            for i, dt in enumerate(dates):
                rows.append((dt, store, item, (i % 3) * store + item))
    return pd.DataFrame(rows, columns=["date", "store", "item", "sales"])


def test_schema_ve_pazartesi_haftalari():
    w = to_weekly(_tiny())
    assert list(w.columns) == WEEKLY_COLUMNS
    assert (pd.DatetimeIndex(w["week"]).weekday == 0).all()
    assert set(w["item_id"]) == {"S1_I1", "S1_I2", "S2_I1", "S2_I2"}
    assert (w["price"] == 1.0).all()
    assert (w["n_customers"] == w["n_orders"]).all()


def test_kismi_haftalar_atilir():
    w = to_weekly(_tiny())
    assert sorted(w["week"].unique()) == [pd.Timestamp("2013-01-07"), pd.Timestamp("2013-01-14")]
    assert len(w) == 4 * 2


def test_toplamlar_korunur():
    df = _tiny()
    w = to_weekly(df)
    s = df[(df["store"] == 2) & (df["item"] == 1)].set_index("date")["sales"]
    beklenen = s["2013-01-07":"2013-01-13"].sum()
    got = w[(w["item_id"] == "S2_I1") & (w["week"] == pd.Timestamp("2013-01-07"))]["qty"].iloc[0]
    assert got == beklenen
    tam = df[(df["date"] >= "2013-01-07") & (df["date"] <= "2013-01-20")]
    assert w["qty"].sum() == tam["sales"].sum()
    # store_qty: aynı mağazadaki tüm serilerin haftalık toplamı
    m1 = w[(w["item_id"].str.startswith("S1_")) & (w["week"] == pd.Timestamp("2013-01-07"))]
    assert (m1["store_qty"] == m1["qty"].sum()).all()


def test_tek_magaza_ve_n_orders():
    w = to_weekly(_tiny(), store=1)
    assert set(w["item_id"]) == {"I1", "I2"}
    r = w[(w["item_id"] == "I1") & (w["week"] == pd.Timestamp("2013-01-07"))].iloc[0]
    # 2013-01-07..13 günleri i=5..11: sales = (i%3)*1+1 -> i%3==0 olan günlerde 1 (>0 yine), tümü > 0
    assert r["n_orders"] == 7 and r["store_open_days"] == 7
