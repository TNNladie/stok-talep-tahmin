"""Demo akışı uçtan uca duman testi (internetsiz, hızlı)."""
import pandas as pd

from src.pipeline import run_demo


def test_demo_pipeline(tmp_path):
    out = run_demo(tmp_path / "results_demo", n_estimators=10)
    s = pd.read_csv(out / "stok_simulasyonu.csv")
    assert {"lgbm_ens", "mmed_8", "ma_8", "croston_sba"} <= set(s["model"])
    assert s["service_level"].nunique() == 3
    assert (out / "predictions_test.parquet").exists()
    assert (out / "figures" / "stok_dengesi.png").exists()
