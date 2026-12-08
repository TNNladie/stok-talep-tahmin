"""Ortak deney düzeneği v2 (tur 3) — experiments/harness.py'yi import edip genişletir.

Yenilikler: (1) 6 katlı "dev" kümesi (Q4 2010 dahil), (2) mağaza-toplamı haftalık metrik (WEEK_STORE_WAPE),
(3) Q4 / yaz kat ortalamaları ayrı, (4) hedef (GOAL) kontrolü, (5) hazır referans tahmin fonksiyonları.

KURAL: model/öznitelik SEÇİMİ yalnızca split="dev" (veya "dev_q4" / "dev_summer") ile yapılır.
split="test" yalnızca orkestratörün kararıyla, seçilen son aday için çalıştırılır.

Kesim kümeleri (hepsi cuma, ufuk 28 gün; veri sonu 2011-12-09):
  dev        = 2010-09-17, 2010-10-15, 2010-11-12 (Q4 2010)  +  2011-06-24, 2011-07-22, 2011-08-19 (yaz 2011)
  dev_q4     = dev'in ilk 3 katı;  dev_summer = dev'in son 3 katı
  test       = 2011-09-16, 2011-10-14, 2011-11-11 (mevcut test katları)
  Q4 2010 katlarında geçmiş yalnızca ~9.5-11 ay: lag-364 / yoy öznitelikleri NaN olur (sorun değil).

predict_fn(df, cut, horizon) -> DataFrame[item_id, date, pred]
  df: tüm günlük tablo; kesimden sonraki qty/price NaN (yalnızca takvim/is_open bilinir), kesim+ufuk sonrası satırlar yok.

Metrikler (kat başına hesaplanıp katlar üzerinde ortalanır):
  MAE        günlük ürün-gün MAE;  WAPE günlük Σ|y-p|/Σy*100
  Bias       Σp/Σy (kat bias'larının ortalaması; "Bias_pooled" tüm katların toplamı)
  WAPE_28g   ürün başına 28 günlük toplam WAPE (stok kararı)
  WEEK_STORE_WAPE  50 ürün toplamı, kesim+1'den başlayan 7 günlük 4 blok: Σ|y-p|/Σy*100
  Ayrıca res["fold_MAE"], res["fold_Bias"], res["fold_WAPE_28g"], res["fold_WEEK_STORE_WAPE"] ve res["q4"], res["summer"]
  (ilgili kat ortalamaları; dev_q4/dev_summer/test'te yalnızca o grup; test'te tüm katlar "q4" sayılır).

HEDEFLER (goal_check): 0.90<=Bias<=1.10, WAPE_28g<=30, WEEK_STORE_WAPE<=15, MAE<=44.0.

Kullanım:
    from experiments.r3.harness_v2 import (load_daily, evaluate_v2, show_v2, goal_check, show_goal,
                                           ref_ensemble, ref_total, ref_ma28, ref_ly)
    daily = load_daily()
    res = evaluate_v2(daily, my_predict, "dev", "benim_model")
    print(show_v2(res)); print(show_goal(res))            # genel; show_goal(res, "q4") Q4 katları için
    # referans tablosu:  python experiments/r3/harness_v2.py   (baseline_dev.csv üretir; test ÇALIŞTIRMAZ)
Yürütme: `cd /home/claude/stok-talep-tahmin && EXP_N_JOBS=2 python experiments/r3/<betik>.py`.
ref_ensemble/ref_total aynı kesimde tek run_ml çağrısını paylaşır (önbellek); tohumlar config'ten
(ensemble.seeds), R3_SEEDS="42,1" ortam değişkeniyle azaltılabilir.
"""
from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments import harness as H1  # noqa: E402
from experiments.harness import CFG, H, load_daily, make_feat  # noqa: E402,F401
from src.evaluation.backtest import run_ml  # noqa: E402

HERE = Path(__file__).resolve().parent

CUTS = {
    "dev_q4": ["2010-09-17", "2010-10-15", "2010-11-12"],
    "dev_summer": ["2011-06-24", "2011-07-22", "2011-08-19"],
    "test": ["2011-09-16", "2011-10-14", "2011-11-11"],
}
CUTS["dev"] = CUTS["dev_q4"] + CUTS["dev_summer"]
# fold grubu: hangi katlar "q4", hangileri "summer" (test: tümü Q4 2011)
GROUPS = {
    "dev": {"q4": [0, 1, 2], "summer": [3, 4, 5]},
    "dev_q4": {"q4": [0, 1, 2]},
    "dev_summer": {"summer": [0, 1, 2]},
    "test": {"q4": [0, 1, 2]},
}
GOALS = {"Bias": (0.90, 1.10), "WAPE_28g": (None, 30.0), "WEEK_STORE_WAPE": (None, 15.0), "MAE": (None, 44.0)}


def cutoffs_v2(daily: pd.DataFrame, split: str) -> list[pd.Timestamp]:
    """Kesim tarihleri; cuma ve veri sonunu aşmama kontrolleri."""
    if split not in CUTS:
        raise ValueError(f"split {sorted(CUTS)} içinden olmalı: {split!r}")
    cuts = [pd.Timestamp(c) for c in CUTS[split]]
    last = daily["date"].max()
    for c in cuts:
        assert c.dayofweek == 4, f"kesim cuma değil: {c.date()}"
        assert c + pd.Timedelta(days=H) <= last, f"kesim+ufuk veri sonunu aşıyor: {c.date()} (son {last.date()})"
    if split == "test":
        assert cuts == [pd.Timestamp(c) for c in H1.cutoffs(daily, "test")], "test kesimleri harness.py ile uyuşmuyor"
    return cuts


def _fold_metrics(m: pd.DataFrame, cut: pd.Timestamp) -> dict:
    y, p = m["qty"].to_numpy(float), m["pred"].to_numpy(float)
    tot = m.groupby("item_id")[["qty", "pred"]].sum()
    blk = ((m["date"] - cut).dt.days - 1) // 7
    wk = m.assign(blk=blk).groupby("blk")[["qty", "pred"]].sum()     # 50 ürün toplamı, 4 haftalık blok
    sy = y.sum()
    return {
        "MAE": float(np.abs(y - p).mean()),
        "WAPE": float(np.abs(y - p).sum() / sy * 100),
        "Bias": float(p.sum() / sy),
        "WAPE_28g": float((tot["qty"] - tot["pred"]).abs().sum() / tot["qty"].sum() * 100),
        "WEEK_STORE_WAPE": float((wk["qty"] - wk["pred"]).abs().sum() / wk["qty"].sum() * 100),
        "_sy": float(sy), "_sp": float(p.sum()),
    }


def _agg(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {k: float(df[k].mean()) for k in ("MAE", "WAPE", "Bias", "WAPE_28g", "WEEK_STORE_WAPE")}
    out["Bias_pooled"] = float(df["_sp"].sum() / df["_sy"].sum())
    return out


def evaluate_v2(daily: pd.DataFrame, predict_fn, split: str = "dev", name: str = "") -> dict:
    """Seçilen kesim kümesinde tüm metrikleri hesaplar. Döner: düz metrik sözlüğü + kat listeleri + q4/summer."""
    t0 = time.time()
    cuts = cutoffs_v2(daily, split)
    rows, preds = [], []
    for i, cut in enumerate(cuts):
        hist = daily[daily["date"] <= cut].copy()
        fut = daily[(daily["date"] > cut) & (daily["date"] <= cut + pd.Timedelta(days=H))]
        fut_in = fut.drop(columns=["qty"]).assign(qty=np.nan, price=np.nan)
        pred = predict_fn(pd.concat([hist, fut_in], ignore_index=True), cut, H)
        m = fut[["item_id", "date", "qty"]].merge(pred[["item_id", "date", "pred"]], on=["item_id", "date"], how="left")
        assert len(m) == len(fut) and m["pred"].notna().all(), "Eksik tahmin var"
        rows.append(_fold_metrics(m, cut))
        preds.append(m.assign(fold=i, cut=cut))
    res = _agg(rows)
    for k in ("MAE", "Bias", "WAPE_28g", "WEEK_STORE_WAPE"):
        res[f"fold_{k}"] = [round(r[k], 3) for r in rows]
    for g, idx in GROUPS[split].items():
        res[g] = _agg([rows[i] for i in idx])
    res.update({"name": name, "split": split, "cuts": [str(c.date()) for c in cuts], "sec": round(time.time() - t0, 1),
                "_preds": pd.concat(preds, ignore_index=True)})
    return res


def goal_check(res: dict, group: str | None = None) -> dict:
    """{metrik: (değer, hedef_metni, '✔'|'✘')}. group: None (tüm katlar) | "q4" | "summer"."""
    r = res[group] if group else res
    out = {}
    for k, (lo, hi) in GOALS.items():
        v = r[k]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        txt = f"{lo}-{hi}" if lo is not None else f"<= {hi}"
        out[k] = (round(v, 3), txt, "✔" if ok else "✘")
    return out


def show_goal(res: dict, group: str | None = None) -> str:
    g = goal_check(res, group)
    return "  ".join(f"{k}={v[0]} ({v[1]}) {v[2]}" for k, v in g.items())


def show_v2(res: dict) -> str:
    s = (f"[{res['split']}] {res['name']:<28} MAE={res['MAE']:.2f} WAPE={res['WAPE']:.1f} Bias={res['Bias']:.3f} "
         f"WAPE_28g={res['WAPE_28g']:.1f} WEEK_STORE_WAPE={res['WEEK_STORE_WAPE']:.1f} ({res['sec']}s)")
    for g in ("q4", "summer"):
        if g in res:
            r = res[g]
            s += (f"\n    {g:<6} MAE={r['MAE']:.2f} Bias={r['Bias']:.3f} WAPE_28g={r['WAPE_28g']:.1f} "
                  f"WEEK_STORE_WAPE={r['WEEK_STORE_WAPE']:.1f}")
    return s + f"\n    fold_MAE={res['fold_MAE']} fold_Bias={res['fold_Bias']}"


def flat_row(res: dict) -> dict:
    """Tek satırlık düz sözlük (CSV için): genel + q4_* + summer_* + kat listeleri."""
    row = {"name": res["name"], "split": res["split"]}
    for k in ("MAE", "WAPE", "Bias", "Bias_pooled", "WAPE_28g", "WEEK_STORE_WAPE"):
        row[k] = round(res[k], 3)
    for g in ("q4", "summer"):
        for k in ("MAE", "Bias", "WAPE_28g", "WEEK_STORE_WAPE"):
            row[f"{g}_{k}"] = round(res[g][k], 3) if g in res else np.nan
    row["fold_MAE"] = res["fold_MAE"]
    row["fold_Bias"] = res["fold_Bias"]
    row["fold_WEEK_STORE_WAPE"] = res["fold_WEEK_STORE_WAPE"]
    row["sec"] = res["sec"]
    return row


# ---------------------------------------------------------------- referans tahmin fonksiyonları
def ma28_level(df: pd.DataFrame, cut) -> pd.Series:
    """Ürün başına kesime kadarki son 28 AÇIK günün qty ortalaması."""
    h = df[(df["date"] <= cut) & (df["is_open"] == 1)].sort_values("date")
    return h.groupby("item_id")["qty"].apply(lambda s: s.tail(28).mean())


def ref_ma28(df, cut, horizon):
    lvl = ma28_level(df, cut)
    fut = df[(df["date"] > cut) & (df["date"] <= cut + pd.Timedelta(days=horizon))][["item_id", "date", "is_open"]].copy()
    fut["pred"] = fut["item_id"].map(lvl).fillna(0).to_numpy() * fut["is_open"].to_numpy()
    return fut[["item_id", "date", "pred"]]


def ref_ly(df, cut, horizon):
    """Geçen yılın aynı hafta günü (t-364) değeri × is_open; t-364 veri başlangıcından önceyse ma28."""
    base = ref_ma28(df, cut, horizon)
    ly = df[["item_id", "date", "qty"]].assign(date=lambda x: x["date"] + pd.Timedelta(days=364)).rename(columns={"qty": "ly"})
    m = base.merge(ly, on=["item_id", "date"], how="left")
    open_ = df[["item_id", "date", "is_open"]]
    m = m.merge(open_, on=["item_id", "date"], how="left")
    m["pred"] = np.where(m["ly"].notna(), m["ly"].fillna(0) * m["is_open"], m["pred"])
    return m[["item_id", "date", "pred"]]


_CACHE: dict = {}


def _seeds_cfg() -> dict:
    cfg = copy.deepcopy(CFG)
    s = os.environ.get("R3_SEEDS")
    if s:
        cfg["ensemble"]["seeds"] = [int(x) for x in s.split(",")]
    cfg["models"]["lightgbm"]["n_jobs"] = int(os.environ.get("EXP_N_JOBS", "2"))
    return cfg


def _run_final(df, cut, horizon) -> pd.DataFrame:
    key = (pd.Timestamp(cut), len(df), float(df.loc[df["date"] <= cut, "qty"].sum()), os.environ.get("R3_SEEDS", ""))
    if key not in _CACHE:
        cfg = _seeds_cfg()
        _CACHE.clear()
        _CACHE[key] = run_ml(make_feat(df), cut, horizon, cfg["models"], ["ensemble", "ensemble_total"],
                             cfg["forecast"].get("target_clip_quantile"), cfg)
    return _CACHE[key]


def ref_ensemble(df, cut, horizon):
    p = _run_final(df, cut, horizon)
    return p[p["model"] == "ensemble"][["item_id", "date", "pred"]]


def ref_total(df, cut, horizon):
    p = _run_final(df, cut, horizon)
    return p[p["model"] == "ensemble_total"][["item_id", "date", "pred"]]


REFS = {"ma28": ref_ma28, "ly": ref_ly, "ensemble": ref_ensemble, "ensemble_total": ref_total}


def build_baseline(path: Path = HERE / "baseline_dev.csv") -> pd.DataFrame:
    daily = load_daily()
    rows = []
    for name, fn in REFS.items():
        res = evaluate_v2(daily, fn, "dev", name)
        print(show_v2(res), flush=True)
        print("   GOAL:", show_goal(res), flush=True)
        rows.append(flat_row(res))
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(build_baseline().drop(columns=["fold_MAE", "fold_Bias", "fold_WEEK_STORE_WAPE"]))
