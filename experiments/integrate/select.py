"""Entegrasyon: ajan bulgularının birleşimlerini YALNIZCA doğrulama katlarında kıyaslar.

Adaylar (hepsi 5 tohumlu LightGBM ortalaması, sonra med28_open ile harman):
  R  : mevcut ayarlı parametreler + mevcut öznitelikler
  B  : Ajan B (Tweedie 1.9, yarı ömür 180 gün zaman ağırlığı) + mevcut öznitelikler
  AB : Ajan B + Ajan A öznitelikleri
Harman ağırlığı w (med28_open payı) 0..1 ızgarası; seçim ölçütü LOFO MAE
(w iki katta seçilir, üçüncüde ölçülür). Çıktı: val_members.parquet, select_results.csv

    python experiments/integrate/select.py            # val
    python experiments/integrate/select.py --test AB 0.5   # seçilen tek aday, testte bir kez
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.agent_a.features_extra import add_extra_features  # noqa: E402
from experiments.harness import H, N_JOBS, cutoffs, lgbm_params, load_daily, make_feat  # noqa: E402
from src.evaluation.backtest import clip_target, train_matrix  # noqa: E402
from src.evaluation.metrics import all_metrics  # noqa: E402
from src.features.build import feature_columns  # noqa: E402
from src.models.ml import make_model  # noqa: E402

SEEDS = [42, 1, 2, 3, 4]
GRID = np.round(np.arange(0, 1.01, 0.1), 2)


def params_for(c):
    p = lgbm_params()
    if c in ("B", "AB"):
        p.update(tweedie_variance_power=1.9, reg_alpha=0.001)
    return p


def hl_for(c):
    return 180 if c in ("B", "AB") else None


def med28_open(hist, fut):
    ho = hist[hist["is_open"] == 1].sort_values("date")
    lvl = ho.groupby("item_id")["qty"].apply(lambda s: s.tail(28).median())
    return fut["item_id"].map(lvl).to_numpy() * fut["is_open"].to_numpy()


def members(split, cands):
    daily = load_daily()
    rows = []
    for i, cut in enumerate(cutoffs(daily, split)):
        hist = daily[daily["date"] <= cut]
        fut = daily[(daily["date"] > cut) & (daily["date"] <= cut + pd.Timedelta(days=H))]
        df = pd.concat([hist, fut.drop(columns=["qty"]).assign(qty=np.nan, price=np.nan)], ignore_index=True)
        base = make_feat(df)
        out = fut[["item_id", "date", "qty", "is_open"]].copy()
        out["fold"] = i
        out["med28_open"] = med28_open(hist, out)
        for c in cands:
            feat = add_extra_features(base, H) if c == "AB" else base
            cols = feature_columns(feat)
            tr = train_matrix(feat, cut)
            te = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=H))]
            y = clip_target(tr, 0.99)
            w = None
            if hl_for(c):
                w = 0.5 ** ((tr["date"].max() - tr["date"]).dt.days.to_numpy() / hl_for(c))
            ps = []
            for s in SEEDS:
                p = params_for(c)
                p["n_jobs"] = N_JOBS
                m = make_model("lightgbm", p)
                m.set_params(random_state=s)
                m.fit(tr[cols].fillna(0), y, sample_weight=w)
                ps.append(np.clip(m.predict(te[cols].fillna(0)), 0, None) * te["is_open"].to_numpy())
            pr = pd.DataFrame({"item_id": te["item_id"].values, "date": te["date"].values, c: np.mean(ps, 0)})
            out = out.merge(pr, on=["item_id", "date"])
            print(f"  kat {i} {c} tamam", flush=True)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def fold_mae(d, col, w):
    pred = (1 - w) * d[col] + w * d["med28_open"]
    return [all_metrics(g["qty"], pred[g.index])["MAE"] for _, g in d.groupby("fold")]


def lofo(d, col):
    folds = sorted(d["fold"].unique())
    errs = []
    for k in folds:
        tr = d[d["fold"] != k]
        te = d[d["fold"] == k]
        best = min(GRID, key=lambda w: np.mean(fold_mae(tr, col, w)))
        errs.append(fold_mae(te, col, best)[0])
    return float(np.mean(errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs=2, metavar=("ADAY", "W"))
    a = ap.parse_args()
    if a.test:
        c, w = a.test[0], float(a.test[1])
        d = members("test", [c])
        d.to_parquet(HERE / f"test_{c}.parquet")
        pred = (1 - w) * d[c] + w * d["med28_open"]
        met = all_metrics(d["qty"], pred)
        print(f"[test] {c} w={w}: MAE={met['MAE']:.3f} WAPE={met['WAPE']:.2f} RMSE={met['RMSE']:.2f} "
              f"folds={[round(x, 3) for x in fold_mae(d, c, w)]}")
        return
    cands = ["R", "B", "AB"]
    p = HERE / "val_members.parquet"
    d = pd.read_parquet(p) if p.exists() else members("val", cands)
    d.to_parquet(p)
    rows = []
    for c in cands:
        curve = {w: np.mean(fold_mae(d, c, w)) for w in GRID}
        wbest = min(curve, key=curve.get)
        rows.append({"aday": c, "tek_basina_MAE": curve[0.0], "en_iyi_w": wbest, "harman_MAE": curve[wbest],
                     "LOFO_MAE": lofo(d, c), "kat_MAE": [round(x, 2) for x in fold_mae(d, c, wbest)]})
    rows.append({"aday": "med28_open", "tek_basina_MAE": np.mean(fold_mae(d, "R", 1.0))})
    r = pd.DataFrame(rows)
    r.to_csv(HERE / "select_results.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
