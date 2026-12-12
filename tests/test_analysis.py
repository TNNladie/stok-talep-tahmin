"""Analiz fonksiyonları testleri: segment ölçütleri ve normallik özeti (sentetik veri)."""
import numpy as np
import pandas as pd

from src.analysis import build_segments, normality_summary, segment_metrics


def _tahmin() -> pd.DataFrame:
    """İki ürün, iki model, iki origin x iki ufuk; elle hesaplanabilir değerler."""
    rows = []
    for model, katsayi in (("a", 1.0), ("b", 2.0)):
        for item, y in (("X", 10.0), ("Y", 100.0)):
            for origin in ("2011-01-03", "2011-01-10"):
                for h in (1, 2):
                    rows.append((model, pd.Timestamp(origin), item, h, y, y * katsayi, 5.0))
    return pd.DataFrame(rows, columns=["model", "origin", "item_id", "h", "y", "pred", "scale"])


def test_segment_metrics_degerleri():
    seg = pd.DataFrame({"item_id": ["X", "Y"], "talep_sinifi": ["smooth", "erratic"]})
    sm = segment_metrics(_tahmin(), seg).set_index(["segment", "model"])
    assert len(sm) == 4
    assert sm.loc[("smooth", "a"), "WAPE"] == 0.0
    assert sm.loc[("smooth", "b"), "WAPE"] == 100.0  # |10-20| / 10
    assert sm.loc[("erratic", "b"), "Bias"] == 2.0
    assert np.isclose(sm.loc[("erratic", "b"), "MASE"], 100.0 / 5.0)
    assert np.isclose(sm.loc[("smooth", "b"), "WAPE_4w"], 100.0)
    assert (sm["n_urun"] == 1).all()


def test_segment_metrics_model_filtresi_ve_tercil():
    items = pd.DataFrame({
        "item_id": list("ABCDEF"), "demand_class": ["smooth"] * 3 + ["erratic"] * 3,
        "total_qty": [1, 2, 3, 4, 5, 6], "bulk_share": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
    })
    seg = build_segments(items)
    assert seg["hacim_tercili"].tolist() == ["düşük", "düşük", "orta", "orta", "yüksek", "yüksek"]
    assert seg["toptan_tercili"].tolist() == ["yüksek", "yüksek", "orta", "orta", "düşük", "düşük"]
    t = _tahmin()
    sm = segment_metrics(t, pd.DataFrame({"item_id": ["X", "Y"], "g": ["s", "s"]}), models=["a"])
    assert set(sm["model"]) == {"a"} and sm["WAPE"].iloc[0] == 0.0


def test_normality_summary_normal_ve_agir_kuyruk():
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(20), 30)
    normal = rng.normal(size=600)
    o = normality_summary(normal, ids)
    assert abs(o["carpiklik"]) < 0.4 and abs(o["fazla_basiklik"]) < 0.8
    assert o["shapiro_p"] > 0.01 and o["dagostino_p"] > 0.01
    assert o["urun_sayisi"] == 20 and o["urun_shapiro_red_payi"] < 0.3
    agir = rng.lognormal(sigma=1.2, size=600)
    o2 = normality_summary(agir, ids)
    assert o2["carpiklik"] > 1.5 and o2["fazla_basiklik"] > 3
    assert o2["shapiro_p"] < 1e-6 and o2["dagostino_p"] < 1e-6
    assert o2["urun_shapiro_red_payi"] > 0.7


def test_normality_summary_nan_temizler():
    z = np.array([0.1, np.nan, -0.2, 0.3, 0.0, 0.5, -0.4, 0.2, 0.1, -0.1])
    o = normality_summary(z, np.array(list("aaaaabbbbb")))
    assert o["n"] == 9
