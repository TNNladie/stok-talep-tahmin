"""Arayüz testleri: uygulama çalışır, stok yeterliyse sipariş gerekmez, CSV doğrulaması hatalı dosyayı reddeder."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ui.logic import build_order_table, parse_on_hand, targets, tr_int, validate_upload

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
pytestmark = pytest.mark.skipif(not (ROOT / "results/forecast_next_4w.csv").exists(), reason="Tahmin dosyaları yok")
IDS = ["85123A", "22423", "20685"]


def _texts(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_app_runs_and_shows_order_slip():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "BU HAFTA SİPARİŞ ET" in _texts(at)


def test_large_on_hand_means_no_order():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.number_input[0].set_value(1_000_000).run()
    assert not at.exception
    text = _texts(at)
    assert "Sipariş gerekmiyor" in text and "BU HAFTA SİPARİŞ ET" not in text


def test_two_week_lead_runs():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.selectbox[1].set_value(2).run()
    assert not at.exception


def test_validate_upload_ok_and_case_insensitive():
    got, errs = validate_upload("item_id,on_hand\n85123a,10\n22423,5.5\n", IDS)
    assert errs == [] and got == {"85123A": 10.0, "22423": 5.5}


def test_validate_upload_rejects_bad_csv():
    got, errs = validate_upload("item_id,on_hand\nXXX,5\n85123A,-3\n22423,abc\n20685,\n85123A,1\n", IDS)
    msg = " | ".join(errs)
    assert got is None
    assert "Tanınmayan" in msg and "XXX" in msg
    assert "negatif" in msg and "sayı olmayan" in msg and "Tekrar eden" in msg


def test_validate_upload_missing_columns_and_empty():
    assert "Eksik sütun" in validate_upload("kod,adet\n1,2\n", IDS)[1][0]
    assert validate_upload("item_id,on_hand\n", IDS)[0] is None
    assert validate_upload(b"", IDS)[0] is None


def test_order_table_and_number_format():
    fc = pd.read_csv(ROOT / "results/forecast_next_4w.csv", dtype={"item_id": str})
    inv = {"review_period_days": 7}
    t = build_order_table(fc, {}, 95, 1, inv)
    assert len(t) == len(fc) and (t["Sipariş at"] >= 0).all() and t["Sipariş at"].is_monotonic_decreasing
    big = build_order_table(fc, {c: 1e9 for c in fc["item_id"]}, 95, 2, inv)
    assert (big["Sipariş at"] == 0).all()
    assert tr_int(1240) == "1.240" and tr_int(1234567) == "1.234.567"


def test_parse_on_hand_accepts_thousands_formats():
    for text, want in [("1240", 1240.0), ("1.240", 1240.0), ("1,240", 1240.0), ("12.345.678", 12345678.0), ("5.5", 5.5),
                       (" 7 ", 7.0), ("0", 0.0)]:
        assert parse_on_hand(text) == (want, "ok"), text
    assert parse_on_hand("-3") == (-3.0, "ok")


def test_parse_on_hand_rejects_ambiguous_and_non_numbers():
    for text in ["1,5", "1,24", "1.240,5", "1,240.5", "1.2405", "0.500", "1.24.0", "12.3456"]:
        assert parse_on_hand(text) == (None, "ambiguous"), text
    for text in ["", "abc", "1e3", "nan", "--"]:
        assert parse_on_hand(text) == (None, "not_number"), text


def test_validate_upload_thousands_and_ambiguous():
    got, errs = validate_upload('item_id,on_hand\n85123A,"1.240"\n22423,"1,240"\n20685,1240\n', IDS)
    assert errs == [] and got == {"85123A": 1240.0, "22423": 1240.0, "20685": 1240.0}
    got, errs = validate_upload('item_id,on_hand\n85123A,"1,5"\n22423,3\n', IDS)
    assert got is None and "belirsiz" in " ".join(errs) and "2" in errs[0]


def test_two_week_lead_uses_quantile_targets_and_is_higher():
    fc = pd.read_csv(ROOT / "results/forecast_next_4w.csv", dtype={"item_id": str})
    assert {"order_up_to_95_l2", "total_3w_q95", "forecast_w1_q05", "forecast_w4_q95"} <= set(fc.columns)
    inv = {"review_period_days": 7}
    for sl in (90, 95, 99):
        t1 = np.array([targets(r, sl, 1, inv)[0] for r in fc.to_dict("records")])
        t2 = np.array([targets(r, sl, 2, inv)[0] for r in fc.to_dict("records")])
        assert (t2 >= t1 - 1e-6).all()  # daha uzun koruma süresi -> hedef stok düşmez
    row = fc.iloc[0].to_dict()
    assert targets(row, 95, 2, inv)[0] == row["order_up_to_95_l2"]
    row_old = {k: v for k, v in row.items() if not k.endswith("_l2")}  # sütunlar yoksa normal yaklaşıma düşer
    assert targets(row_old, 95, 2, inv)[0] > 0
