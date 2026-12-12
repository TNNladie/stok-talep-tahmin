"""Model seçimi ve değerlendirme: python -m src.train_model --stage validation | test --model <ad> | figures.

Doğrulama aşaması aday yapılandırmaları doğrulama origin'lerinde dener ve results/model_experiments.csv'ye yazar.
Test aşaması seçilen yapılandırmayı (FINAL_CONFIG) ve tüm temel yöntemleri test origin'lerinde bir kez çalıştırır.
"""
import argparse
import re
import time

import pandas as pd
from joblib import Parallel, delayed

from src.config import ROOT, load_config
from src.evaluation.backtest import evaluate, origins_from_config, run_backtest
from src.evaluation.metrics import wape
from src.features.weekly import GROUPS
from src.models import gbm
from src.models.baselines import BASELINES
from src.models.gbm import lgbm_forecaster

RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "interim" / "model_cache"
EXPERIMENTS = RESULTS / "model_experiments.csv"
PERIOD_SPLIT = pd.Timestamp("2011-01-01")  # doğrulama dönemleri: 2010 sonbahar / 2011 bahar-yaz


def base_cfg(**kw) -> dict:
    """Varsayılan aday yapılandırma; kw ile üzerine yazılır (params ve kwargs birleştirilir)."""
    cfg = {"params": {}, "target": "scaled", "n_seeds": 1, "kwargs": {}}
    for k, v in kw.items():
        if k in ("params", "kwargs"):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg


def make_grid() -> dict[str, tuple[str, dict]]:
    """Aday yapılandırmalar: ad -> (açıklama, cfg). Yeni adaylar buraya eklenir."""
    g: dict[str, tuple[str, dict]] = {}
    g["g00_scaled_l1"] = ("ölçekli hedef (y/s), l1, tüm öznitelikler", base_cfg())
    g["g01_scaled_l2"] = ("ölçekli hedef, l2", base_cfg(params={"objective": "l2"}))
    g["g02_scaled_l1_wscale"] = ("ölçekli hedef, l1, örnek ağırlığı = s", base_cfg(kwargs={"weight": "scale"}))
    g["g03_scaled_l2_wscale"] = (
        "ölçekli hedef, l2, ağırlık = s",
        base_cfg(params={"objective": "l2"}, kwargs={"weight": "scale"}),
    )
    g["g04_raw_tweedie"] = (
        "ham qty, tweedie, normalize yok",
        base_cfg(target="raw", params={"objective": "tweedie", "tweedie_variance_power": 1.3}),
    )
    g["g05_raw_poisson"] = ("ham qty, poisson", base_cfg(target="raw", params={"objective": "poisson"}))
    g["g06_log_l2"] = ("log1p hedef, l2, normalize yok", base_cfg(target="log", params={"objective": "l2"}))
    g["g07_scaled_l1_winsor"] = ("ölçekli l1 + hedef %99 winsor", base_cfg(kwargs={"winsor": 0.99}))
    g["g08_scaled_l1_itemcat"] = ("ölçekli l1 + item_id kategorik", base_cfg(kwargs={"item_cat": True}))
    ic = {"item_cat": True}
    # Öznitelik grubu ablasyonu (item_id kategorik taban üzerinde, her seferinde bir grubu çıkar)
    for grp in GROUPS:
        keep = [x for x in GROUPS if x != grp]
        g[f"a_drop_{grp}"] = (f"g08 - {grp} grubu çıkarıldı", base_cfg(kwargs={**ic, "groups": keep}))
    for sc in ("median_8", "median_13", "mean_26", "ewm_01"):
        g[f"s_scale_{sc}"] = (f"g08, ölçek s = {sc}+1", base_cfg(kwargs={**ic, "scale_col": sc}))
    # Hiperparametre taraması (item_cat taban)
    hp = {
        "h1_small": {"num_leaves": 7, "min_child_samples": 100, "n_estimators": 300},
        "h2_trees150": {"n_estimators": 150},
        "h3_trees800_lr02": {"n_estimators": 800, "learning_rate": 0.02},
        "h4_leaves31_mcs30": {"num_leaves": 31, "min_child_samples": 30},
        "h5_mcs200": {"min_child_samples": 200},
        "h6_ff05": {"feature_fraction": 0.5},
        "h7_huber": {"objective": "huber", "alpha": 1.0},
        "h8_q55": {"objective": "quantile", "alpha": 0.55},
        "h9_l2reg30_ff05": {"reg_lambda": 30.0, "feature_fraction": 0.5, "n_estimators": 250},
    }
    for k, pr in hp.items():
        g[k] = (f"g08 + {pr}", base_cfg(params=pr, kwargs=ic))
    # Birleşik adaylar: küçük model + ölçek mean_26 + öznitelik alt kümeleri
    sm = {"num_leaves": 7, "min_child_samples": 100, "n_estimators": 250}
    subsets = {
        "all": None,
        "core": ["roll", "ewm", "orders"],
        "core_cal": ["roll", "ewm", "orders", "calendar"],
        "core_cal_ya": ["roll", "ewm", "orders", "calendar", "yearago"],
        "nolags_nozero": ["roll", "ewm", "trend", "orders", "store", "price", "calendar", "yearago"],
    }
    for k, grp in subsets.items():
        g[f"c_{k}"] = (
            f"küçük model, s=mean_26, item_cat, öznitelikler: {k}",
            base_cfg(params=sm, kwargs={**ic, "scale_col": "mean_26", "groups": grp}),
        )
    g["c_all_noitem"] = ("küçük model, s=mean_26, item_cat YOK", base_cfg(params=sm, kwargs={"scale_col": "mean_26"}))
    s26 = {**ic, "scale_col": "mean_26"}
    g["d_all_5seeds"] = ("c_all, 5 tohum ortalaması", base_cfg(params=sm, n_seeds=5, kwargs=s26))
    g["d_nolags_5seeds"] = (
        "c_nolags_nozero, 5 tohum",
        base_cfg(params=sm, n_seeds=5, kwargs={**s26, "groups": subsets["nolags_nozero"]}),
    )
    g["d_all_5seeds_winsor"] = ("c_all, 5 tohum + winsor 0.99", base_cfg(params=sm, n_seeds=5, kwargs={**s26, "winsor": 0.99}))
    return g


def load_weekly() -> pd.DataFrame:
    cfg = load_config()
    w = pd.read_parquet(ROOT / cfg["data"]["weekly_path"])
    w["week"] = pd.to_datetime(w["week"])
    return w


def get_origins(weekly: pd.DataFrame, split: str) -> list[pd.Timestamp]:
    cfg = load_config()
    fc = cfg["forecast"]
    return origins_from_config(weekly["week"], cfg["backtest"][split], fc["horizon_weeks"], fc["step_weeks"])


def parallel_backtest(weekly: pd.DataFrame, fc: dict, origins: list, horizon: int, n_jobs: int = 4) -> pd.DataFrame:
    """Origin'leri süreçlere bölerek run_backtest çalıştırır (sonuç sıralı çalıştırmayla aynıdır)."""
    chunks = [origins[i::n_jobs] for i in range(n_jobs)]
    parts = Parallel(n_jobs=n_jobs)(delayed(run_backtest)(weekly, fc, c, horizon) for c in chunks if c)
    return pd.concat(parts, ignore_index=True).sort_values(["model", "origin", "item_id", "h"]).reset_index(drop=True)


def period_wapes(preds: pd.DataFrame) -> tuple[float, float]:
    a = preds[preds["origin"] < PERIOD_SPLIT]
    b = preds[preds["origin"] >= PERIOD_SPLIT]
    return wape(a["y"], a["pred"]), wape(b["y"], b["pred"])


def log_experiment(name: str, desc: str, preds: pd.DataFrame, seconds: float) -> dict:
    """Bir yapılandırmanın doğrulama sonucunu model_experiments.csv'ye yazar (aynı ad varsa değiştirir)."""
    ov = evaluate(preds)["overall"].iloc[0]
    p1, p2 = period_wapes(preds)
    rec = {
        "name": name,
        "description": desc,
        "val_WAPE": round(ov["WAPE"], 3),
        "val_WAPE_4w": round(ov["WAPE_4w"], 3),
        "val_Bias": round(ov["Bias"], 3),
        "val_MASE": round(ov["MASE"], 3),
        "val_WAPE_2010": round(p1, 3),
        "val_WAPE_2011": round(p2, 3),
        "n_origins": preds["origin"].nunique(),
        "seconds": round(seconds, 1),
    }
    old = pd.read_csv(EXPERIMENTS) if EXPERIMENTS.exists() else pd.DataFrame()
    if len(old):
        old = old[old["name"] != name]
    pd.concat([old, pd.DataFrame([rec])], ignore_index=True).to_csv(EXPERIMENTS, index=False)
    return rec


def run_validation(only: str | None, force: bool) -> None:
    RESULTS.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    weekly = load_weekly()
    H = load_config()["forecast"]["horizon_weeks"]
    origins = get_origins(weekly, "validation")
    # Temel yöntemler (karşılaştırma için de önbelleğe alınır)
    bp = CACHE / "baselines.parquet"
    if not bp.exists():
        parallel_backtest(weekly, BASELINES, origins, H).to_parquet(bp)
    for name, (desc, cfg) in make_grid().items():
        if only and not re.search(only, name):
            continue
        path = CACHE / f"{name}.parquet"
        if path.exists() and not force:
            continue
        t0 = time.time()
        fc = {name: lgbm_forecaster(cfg["params"], cfg["target"], cfg["n_seeds"], **cfg["kwargs"])}
        preds = parallel_backtest(weekly, fc, origins, H)
        preds.to_parquet(path)
        rec = log_experiment(name, desc, preds, time.time() - t0)
        print(f"{name:34s} WAPE {rec['val_WAPE']:.2f}  4w {rec['val_WAPE_4w']:.2f}  bias {rec['val_Bias']:.2f}  "
              f"p1 {rec['val_WAPE_2010']:.2f} p2 {rec['val_WAPE_2011']:.2f}  ({rec['seconds']:.0f}s)", flush=True)
    log_blends()
    show_ranking()


def log_blends() -> None:
    """Seçilen LGBM ile temel yöntemlerin harmanlarını (önbellekteki tahminlerden) doğrulamada değerlendirip kaydeder."""
    key = ["origin", "item_id", "h"]
    bl = pd.read_parquet(CACHE / "baselines.parquet")
    for m, d in bl.groupby("model"):
        log_experiment(f"baseline_{m}", "temel yöntem (referans)", d, 0.0)
    path = CACHE / "d_all_5seeds.parquet"
    if not path.exists():
        return
    b = pd.read_parquet(CACHE / "baselines.parquet")
    g = pd.read_parquet(path)
    gi = g.set_index(key)
    base = {m: b[b["model"] == m].set_index(key)["pred"].reindex(gi.index) for m in ("mmed_8", "seasonal_ma_8")}
    blends = {
        "e_blend_lgbm70_mmed8_30": {"mmed_8": 0.3},
        "e_blend_lgbm60_mmed8_20_sma8_20": {"mmed_8": 0.2, "seasonal_ma_8": 0.2},
    }
    for name, wts in blends.items():
        p = (1 - sum(wts.values())) * gi["pred"] + sum(w * base[m] for m, w in wts.items())
        d = g.copy()
        d["pred"] = p.reindex(pd.MultiIndex.from_frame(g[key])).to_numpy()
        log_experiment(name, f"d_all_5seeds + {wts} (ağırlıklı harman)", d, 0.0)


def show_ranking(top: int = 20) -> None:
    if not EXPERIMENTS.exists():
        return
    df = pd.read_csv(EXPERIMENTS).sort_values("val_WAPE")
    cols = ["name", "val_WAPE", "val_WAPE_4w", "val_Bias", "val_MASE", "val_WAPE_2010", "val_WAPE_2011"]
    print(df[cols].head(top).to_string(index=False))


def run_test() -> None:
    """Seçilen yapılandırmayı (FINAL_CONFIG) ve tüm temel yöntemleri test origin'lerinde bir kez çalıştırır; çıktıları yazar."""
    from src.make_figures import make_all

    RESULTS.mkdir(exist_ok=True)
    weekly = load_weekly()
    H = load_config()["forecast"]["horizon_weeks"]
    name = gbm.FINAL_CONFIG["name"]
    fcs = {**BASELINES, name: gbm.final_forecaster()}
    for split in ("validation", "test"):
        t0 = time.time()
        preds = parallel_backtest(weekly, fcs, get_origins(weekly, split), H)
        preds["split"] = split
        res = evaluate(preds)
        res["overall"].round(3).to_csv(RESULTS / f"model_comparison_{split}.csv", index=False)
        preds.to_parquet(RESULTS / f"predictions_{split}.parquet", index=False)
        if split == "test":
            res["by_h"].round(3).to_csv(RESULTS / "by_h_test.csv", index=False)
        print(f"\n== {split} ({time.time() - t0:.0f} sn) ==")
        print(res["overall"].round(3).to_string(index=False))
    make_all(weekly, name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["validation", "test", "rank"], default="validation")
    ap.add_argument("--only", default=None, help="doğrulamada yalnızca ada uyan (regex) adaylar")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", default="final", help="yalnızca 'final' (FINAL_CONFIG) desteklenir")
    a = ap.parse_args()
    if a.stage == "validation":
        run_validation(a.only, a.force)
    elif a.stage == "test":
        run_test()
    elif a.stage == "rank":
        show_ranking()


if __name__ == "__main__":
    main()
