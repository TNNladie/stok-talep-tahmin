"""Arayüz testleri: uygulama çalışır, stok yeterliyse sipariş gerekmez, CSV doğrulaması hatalı dosyayı reddeder.

Uygulama verisi gitignore'da olduğundan (CI'da yok) testler sentetik veriyle geçici bir STOK_ROOT kurar.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from scipy.stats import norm
from streamlit.testing.v1 import AppTest

from src.data.demo import make_demo_weekly
from src.inventory.policy import recommend, recommend_quantile
from src.ui.logic import build_order_table, parse_on_hand, targets, tr_int, validate_upload

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
IDS = ["85123A", "22423", "20685"]
QS = {5: 0.05, 10: 0.1, 25: 0.25, 50: 0.5, 75: 0.75, 90: 0.9, 95: 0.95}
INV = {"lead_time_days": 7, "review_period_days": 7}


def _forecast_table(weekly: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Sentetik haftalıktan tahmin tablosu (gerçek şema): son 8 hafta ortalaması + normal kuantiller + gerçek politika kodu"""
    last = weekly["week"].max()
    desc = items.set_index("item_id")["description"]
    rows = []
    for item, g in weekly.groupby("item_id"):
        tail = g.sort_values("week")["qty"].tail(8)
        mu, sd = float(tail.mean()), float(tail.std() + 1e-6)
        row = {"item_id": item, "description": desc[item], "last_data_week": last.date().isoformat()}
        row.update({f"forecast_w{h}": mu for h in range(1, 5)})
        r = recommend(np.full(4, mu), sd, 0.0, INV["lead_time_days"], INV["review_period_days"], 0.95)
        row.update(forecast_total_4w=4 * mu, residual_std_week=sd, safety_stock=r.safety_stock, reorder_point=r.reorder_point,
                   order_up_to=r.order_up_to, order_qty=r.order_qty)
        for h in range(1, 5):
            row.update({f"forecast_w{h}_q{p:02d}": max(0.0, mu + sd * norm.ppf(lv)) for p, lv in QS.items()})
        for k in (2, 3, 4):
            qk = {lv: max(0.0, k * mu + sd * np.sqrt(k) * norm.ppf(lv)) for lv in (*QS.values(), 0.99)}
            if k < 4:
                row.update({f"total_{k}w_q{p:02d}": qk[lv] for p, lv in QS.items()})
                row[f"total_{k}w_q99"] = qk[0.99]
                for sl in (0.90, 0.95, 0.99):  # 1 hf tedarik: 2 hf toplam; 2 hf tedarik (_l2): 3 hf toplam
                    suf, days = ("", 7) if k == 2 else ("_l2", 14)
                    rq = recommend_quantile(qk, sl, 0.0, days, INV["review_period_days"], (days + 7) / 7.0)
                    row[f"order_up_to_{round(sl * 100)}{suf}"] = rq.order_up_to
                    row[f"safety_stock_{round(sl * 100)}{suf}"] = rq.safety_stock
            else:
                row.update({f"total_4w_q{p:02d}": qk[lv] for p, lv in QS.items() if p in (10, 50, 90)})
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def _build_root(root: Path) -> Path:
    """Uygulamanın okuduğu tüm dosyaları sentetik veriyle root altında üretir."""
    weekly = make_demo_weekly(n_items=6, n_weeks=60)
    items = pd.DataFrame({"item_id": sorted(weekly["item_id"].unique())})
    items["description"] = [f"DEMO URUN {i}" for i in items["item_id"]]
    items["rank"] = np.arange(1, len(items) + 1)
    for d in ("data/processed", "results", "reports/figures"):  # şekiller yok: uygulama çökmemeli
        (root / d).mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(root / "data/processed/weekly.parquet", index=False)
    items.to_parquet(root / "data/processed/items.parquet", index=False)
    _forecast_table(weekly, items).to_csv(root / "results/forecast_next_4w.csv", index=False)
    (root / "results/mc_params.json").write_text(json.dumps({"rho": 0.28}), encoding="utf-8")
    pd.DataFrame({"model": ["lgbm_ens", "mmed_8"], "MAE": [1.0, 1.1], "RMSE": [2.0, 2.2], "WAPE": [50.0, 52.0],
                  "Bias": [0.1, 0.2], "MASE": [0.9, 0.95], "WAPE_4w": [37.0, 40.0]}).to_csv(
        root / "results/model_comparison_test.csv", index=False)
    pd.DataFrame({"method": "residual", "level": ["weekly", "total_2w", "total_4w"], "pinball": [0.17, 0.14, 0.12],
                  "coverage_80": [0.79, 0.8, 0.8], "coverage_90": [0.89, 0.9, 0.9]}).to_csv(
        root / "results/quantile_test.csv", index=False)
    cost = pd.DataFrame([(pol, "lgbm_ens", sl, sc, 0.95, 10, 100.0, 50.0, 60.0, 0, 110.0)
                         for pol in ("point_normal", "quantile") for sl in (0.9, 0.95, 0.99) for sc in ("fixed", "random_1_2w")],
                        columns=["policy", "method", "service_level", "lead_time_scenario", "fill_rate", "stockout_weeks",
                                 "avg_on_hand", "holding_cost", "stockout_cost", "order_cost", "total_cost"])
    cost.to_csv(root / "results/stok_maliyet.csv", index=False)
    return root


@pytest.fixture
def app_root(tmp_path, monkeypatch) -> Path:
    root = _build_root(tmp_path)
    monkeypatch.setenv("STOK_ROOT", str(root))
    st.cache_data.clear()  # önceki testin kökünden kalan önbelleği at
    yield root
    st.cache_data.clear()


@pytest.fixture
def fc(app_root) -> pd.DataFrame:
    return pd.read_csv(app_root / "results/forecast_next_4w.csv", dtype={"item_id": str})


def _texts(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_app_runs_and_shows_order_slip(app_root):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "BU HAFTA SİPARİŞ ET" in _texts(at)


def test_large_on_hand_means_no_order(app_root):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.number_input[0].set_value(1_000_000).run()
    assert not at.exception
    text = _texts(at)
    assert "Sipariş gerekmiyor" in text and "BU HAFTA SİPARİŞ ET" not in text


def test_model_tab_shows_ml_models_and_mape(app_root):
    pd.DataFrame({"model": ["xgboost", "random_forest", "lgbm_ens"], "MAE": [0.9, 1.2, 1.0], "RMSE": [2.0, 2.1, 2.0],
                  "WAPE": [49.0, 55.0, 50.0], "Bias": [0.8, 1.0, 0.9], "MASE": [0.8, 0.9, 0.9], "WAPE_4w": [36.0, 38.0, 37.0],
                  "MAPE": [113.0, 159.0, 112.0]}).to_csv(app_root / "results/ml_karsilastirma_test.csv", index=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    t = next(d.value for d in at.dataframe if "Tür" in d.value.columns)
    assert t["Model"].tolist()[0] == "XGBoost" and "Random Forest" in t["Model"].tolist()
    assert len(t) == 4 and "MAPE (%)" in t.columns  # mmed_8 eski tablodan gelir, lgbm_ens yinelenmez


def test_scenarios_follow_order_rule(app_root):
    at = AppTest.from_file(APP, default_timeout=60).run()
    t = next(d.value for d in at.dataframe if "Senaryo" in d.value.columns)
    assert t["Sipariş"].tolist()[0] == "0" and t["Sipariş"].tolist()[1] != "0" and t["Sipariş"].tolist()[2] == "0"


def test_two_week_lead_runs(app_root):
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


def test_order_table_and_number_format(fc):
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


def test_two_week_lead_uses_quantile_targets_and_is_higher(fc):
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
