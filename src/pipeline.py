"""Uçtan uca akış: veri -> temizleme -> backtest -> sonuç tabloları.

    python -m src.pipeline            # config.yaml'daki kaynak
    python -m src.pipeline --demo     # internetsiz sentetik veri
Sonrasında final model:  python -m src.models.train
"""
import argparse
import warnings

import pandas as pd

from src.config import ROOT, load_config
from src.data.clean import clean_store_item, clean_with_lines, make_demo_data, make_demo_lines
from src.evaluation.backtest import backtest
from src.evaluation.segments import classify, segment_metrics
from src.models.ml import FINAL_MODEL, ML_MODELS, STOCK_MODEL, TOTAL_MODEL

warnings.filterwarnings("ignore", category=UserWarning)


def load_data(cfg: dict, demo: bool) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """(günlük tablo, kalem tablosu). Kalem tablosu yalnızca fatura verisinde (veya sentetik demo olarak) vardır;
    yoksa None döner ve `stock` modeli `ensemble_total`'a geri düşer."""
    if demo or cfg["data"]["source"] == "demo":
        daily = make_demo_data()
        return daily, make_demo_lines(daily)
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    if cfg["data"]["source"] == "online_retail_ii":
        raw = pd.read_parquet(raw_dir / "online_retail_ii.parquet")
        return clean_with_lines(raw, cfg["data"]["country"], cfg["data"]["top_n_items"])
    return clean_store_item(pd.read_csv(raw_dir / "train.csv")), None


def load_daily(cfg: dict, demo: bool) -> pd.DataFrame:
    return load_data(cfg, demo)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    cfg = load_config()

    daily, lines = load_data(cfg, args.demo)
    out = ROOT / cfg["data"]["processed_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out, index=False)
    lines_path = out.parent / "lines.parquet"
    if lines is not None:
        lines.to_parquet(lines_path, index=False)
        print(f"Kalem tablosu: {len(lines):,} satır -> {lines_path.relative_to(ROOT)}")
    elif lines_path.exists():
        lines_path.unlink()               # eski veriye ait kalem tablosu bu günlük tabloyla tutarsız olurdu
    print(f"Günlük tablo: {len(daily):,} satır, {daily['item_id'].nunique()} ürün "
          f"({daily['date'].min().date()} → {daily['date'].max().date()})")

    preds, summary = backtest(daily, cfg, ML_MODELS + [FINAL_MODEL, TOTAL_MODEL, STOCK_MODEL], lines=lines)
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    preds.to_parquet(res / "predictions.parquet", index=False)
    summary.round(3).to_csv(res / "model_comparison.csv")
    seg = classify(daily)
    seg.to_csv(res / "item_segments.csv", index=False)
    seg_models = ML_MODELS + [FINAL_MODEL, TOTAL_MODEL, STOCK_MODEL, "ma_28", "ma_28_open", "mm_28_open"]
    segment_metrics(preds, seg, seg_models).round(3).to_csv(res / "segment_metrics.csv", index=False)
    print("\nModel karşılaştırması (test katlarının ortalaması):\n", summary.round(3))


if __name__ == "__main__":
    main()
