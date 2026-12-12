"""Olasılıksal (kuantil) tahminler: haftalık talep ve 2/4 haftalık toplam talep için q05 ... q95.

İki yöntem doğrulamada karşılaştırılır, yalnızca doğrulama pinball kaybına göre seçilir; test bir kez çalışır.
  lgbm     : LightGBM kuantil regresyonu (her q için ayrı model; hedef y/s, nokta modelle aynı eğitim çerçevesi).
  residual : nokta tahmin (lgbm_ens) + önceki dönemin ölçekli hata (y - pred)/scale kuantilleri (ufuk bazında).

    python -m src.models.quantile --stage validation
    python -m src.models.quantile --stage test
"""
import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import ROOT, load_config
from src.evaluation.backtest import _naive_scale, origins_from_config
from src.features.weekly import build_future_frame, build_training_frame
from src.models import gbm

QUANTILES: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
QCOLS: list[str] = [f"q{round(q * 100):02d}" for q in QUANTILES]
TOTALS: tuple[int, ...] = (2, 4)  # toplam talep pencereleri (hafta); 2 = koruma süresi P = 14 gün
FORECAST_TOTALS: tuple[int, ...] = (2, 3, 4)  # --forecast için; 3 = 2 haftalık tedarikte koruma süresi (L + R = 21 gün)
METHODS = ("lgbm", "residual")
RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "interim" / "quantile_cache"
CALIB_PATH = RESULTS / "quantile_calibration_preds.parquet"
CALIB_ORIGINS = {"start": "2010-05-03", "end": "2010-08-23"}  # doğrulama öncesi kalibrasyon origin'leri
SCALE_COL = "mean_26"
MODEL_NAME = gbm.FINAL_CONFIG["name"]


# ---------------------------------------------------------------- metrikler
def finalize_quantiles(arr: np.ndarray) -> np.ndarray:
    """Negatifleri 0'a kırpar ve kuantilleri satır başına sıralayarak monoton yapar."""
    return np.sort(np.clip(np.asarray(arr, float), 0.0, None), axis=1)


def pinball_loss(y: np.ndarray, qpred: np.ndarray, quantiles: tuple[float, ...] = QUANTILES) -> float:
    """Ortalama pinball kaybı: q üzerinden ortalama, toplam kayıp / sum(y) (WAPE benzeri ölçekleme)."""
    y = np.asarray(y, float)[:, None]
    q = np.asarray(quantiles, float)[None, :]
    d = y - np.asarray(qpred, float)
    loss = np.maximum(q * d, (q - 1.0) * d)
    return float(loss.sum() / len(quantiles) / y.sum())


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Gerçek değerin [lo, hi] aralığında kalma oranı."""
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def evaluate_quantiles(df: pd.DataFrame, ycol: str) -> dict[str, float]:
    """Bir kuantil tablosu için pinball, %80/%90 kapsama ve aralık genişliği (mutlak ve sum(y)'ye oranı)."""
    y = df[ycol].to_numpy(float)
    out = {"pinball": pinball_loss(y, df[QCOLS].to_numpy()), "n": len(df)}
    for lvl, (lo, hi) in {"80": ("q10", "q90"), "90": ("q05", "q95")}.items():
        out[f"coverage_{lvl}"] = coverage(y, df[lo].to_numpy(), df[hi].to_numpy())
        w = (df[hi] - df[lo]).to_numpy()
        out[f"width_{lvl}"] = float(w.mean())
        out[f"width_{lvl}_rel"] = float(w.sum() / y.sum())
    return out


def metrics_table(method: str, weekly: pd.DataFrame, total: pd.DataFrame) -> pd.DataFrame:
    rows = [{"method": method, "level": "weekly", **evaluate_quantiles(weekly, "y")}]
    for k in TOTALS:
        rows.append({"method": method, "level": f"total_{k}w", **evaluate_quantiles(total[total["k"] == k], "y_total")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (a) LightGBM kuantil regresyonu
def _qparams(q: float) -> dict:
    return {**gbm.BASE_PARAMS, **gbm.FINAL_CONFIG["params"], "objective": "quantile", "alpha": q, "random_state": 17}


def _fit_predict_q(x: pd.DataFrame, y: np.ndarray, xf: pd.DataFrame) -> np.ndarray:
    """Her q için ayrı model; (n_future, n_q) ham tahmin."""
    return np.column_stack([lgb.LGBMRegressor(**_qparams(q)).fit(x, y).predict(xf) for q in QUANTILES])


def lgbm_quantile_forecast(
    history: pd.DataFrame, future: pd.DataFrame, horizon: int = 4, totals: tuple[int, ...] = TOTALS
) -> tuple[np.ndarray, dict[int, pd.DataFrame]]:
    """Doğrudan çok ufuklu kuantil tahmin. Dönüş: future satırlarıyla aynı sırada (n, 7) matris ve k -> toplam tablosu.

    Toplam modelleri: çapa özniteliklerinden (h=1 satırları) k haftalık toplam y / s hedefi; h özniteliği k'ya sabitlenir.
    """
    tr = build_training_frame(history, horizon)
    cols = gbm._select_columns(None, True, True)
    cats = pd.Index(sorted(history["item_id"].unique()))
    fut = build_future_frame(history, future)
    xf = gbm._prepare(fut, True, cols, cats, SCALE_COL)
    sf = gbm._scale(fut, SCALE_COL)
    x = gbm._prepare(tr, True, cols, cats, SCALE_COL)
    weekly = finalize_quantiles(_fit_predict_q(x, tr["y"].to_numpy(float) / gbm._scale(tr, SCALE_COL), xf) * sf[:, None])
    yw = tr.pivot_table(index=["item_id", "anchor"], columns="h", values="y")
    base = tr[tr["h"] == 1].set_index(["item_id", "anchor"])
    f1 = fut[fut["h"] == 1].reset_index(drop=True)
    out_tot = {}
    for k in totals:
        yt = yw[list(range(1, k + 1))].sum(axis=1, min_count=k).dropna()
        b = base.loc[yt.index].reset_index().assign(h=k)
        x_k = gbm._prepare(b, True, cols, cats, SCALE_COL)
        fk = f1.assign(h=k)
        pk = _fit_predict_q(x_k, yt.to_numpy() / gbm._scale(b, SCALE_COL), gbm._prepare(fk, True, cols, cats, SCALE_COL))
        pk = finalize_quantiles(pk * gbm._scale(fk, SCALE_COL)[:, None])
        out_tot[k] = pd.DataFrame(pk, columns=QCOLS).assign(item_id=f1["item_id"].to_numpy(), k=k)
    return weekly, out_tot


def _lgbm_one_origin(w: pd.DataFrame, origin: pd.Timestamp, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    history = w[w["week"] <= origin]
    items = history["item_id"].unique()
    future = pd.DataFrame({"item_id": np.repeat(items, horizon), "h": np.tile(np.arange(1, horizon + 1), len(items))})
    future["week"] = origin + pd.to_timedelta(future["h"] * 7, unit="D")
    wk, tot = lgbm_quantile_forecast(history, future[["item_id", "week", "h"]], horizon)
    truth = w.set_index(["item_id", "week"])["qty"]
    out = future.assign(origin=origin, y=truth.reindex(pd.MultiIndex.from_frame(future[["item_id", "week"]])).to_numpy())
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(wk, columns=QCOLS)], axis=1)
    td = pd.concat(tot.values(), ignore_index=True).assign(origin=origin)
    ysum = {}
    for k in TOTALS:
        e = out[out["h"] <= k].groupby("item_id")["y"].agg(["sum", "count"])
        ysum[k] = e["sum"].where(e["count"] == k)
    td["y_total"] = [ysum[k].get(i, np.nan) for i, k in zip(td["item_id"], td["k"])]
    return out, td


def run_lgbm_quantile(weekly: pd.DataFrame, origins: list, horizon: int, n_jobs: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Origin'leri süreçlere dağıtarak (a) yöntemini çalıştırır. Dönüş: haftalık ve toplam tablolar."""
    w = weekly.sort_values(["item_id", "week"]).reset_index(drop=True)
    parts = Parallel(n_jobs=n_jobs)(delayed(_lgbm_one_origin)(w, pd.Timestamp(o), horizon) for o in origins)
    wk = pd.concat([p[0] for p in parts], ignore_index=True)
    tot = pd.concat([p[1] for p in parts], ignore_index=True)
    return _order_cols(wk, tot)


def _order_cols(wk: pd.DataFrame, tot: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    wk = wk[["item_id", "origin", "week", "h", "y", *QCOLS]].sort_values(["origin", "item_id", "h"]).reset_index(drop=True)
    tot = tot[["item_id", "origin", "k", "y_total", *QCOLS]].sort_values(["origin", "k", "item_id"]).reset_index(drop=True)
    return wk, tot


# ---------------------------------------------------------------- (b) artık (kalıntı) tabanlı
def _pool_quantiles(r: np.ndarray, min_n: int = 30) -> np.ndarray:
    if len(r) < min_n:
        raise ValueError(f"Kalibrasyon havuzu çok küçük ({len(r)} < {min_n})")
    return np.quantile(r, QUANTILES)


def residual_quantile_forecast(
    point: pd.DataFrame, calib: pd.DataFrame, totals: tuple[int, ...] = TOTALS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nokta tahmin + geçmiş ölçekli hata kuantilleri.

    point: origin, item_id, week, h, pred, scale (y varsa çıktıya taşınır). calib: origin, item_id, week, h, y, pred, scale
    (nokta modelin önceki geriye dönük test tahminleri). Her origin o için yalnızca hedef haftası <= o olan hatalar
    (toplamlar için origin + k hafta <= o) kullanılır; böylece o anda gözlenmiş veri dışında bilgi sızmaz.
    `totals`: üretilecek toplam pencereleri (varsayılan TOTALS; --forecast 3 haftalığı da ister).
    """
    c = calib.dropna(subset=["y"]).copy()
    c["r"] = (c["y"] - c["pred"]) / c["scale"]
    c["origin"], c["week"] = pd.to_datetime(c["origin"]), pd.to_datetime(c["week"])
    ctot = {}
    for k in totals:
        g = c[c["h"] <= k].groupby(["origin", "item_id"])
        g = g.agg(y=("y", "sum"), p=("pred", "sum"), n=("h", "size"), sc=("scale", "first"))
        g = g[g["n"] == k].reset_index()
        g["r"] = (g["y"] - g["p"]) / g["sc"]
        g["avail"] = g["origin"] + pd.Timedelta(weeks=k)
        ctot[k] = g
    wk_parts, tot_parts = [], []
    p = point.copy()
    p["origin"] = pd.to_datetime(p["origin"])
    for o, po in p.groupby("origin"):
        rq = {h: _pool_quantiles(c.loc[(c["h"] == h) & (c["week"] <= o), "r"].to_numpy()) for h in po["h"].unique()}
        q = np.vstack([po["pred"].to_numpy()[i] + po["scale"].to_numpy()[i] * rq[h] for i, h in enumerate(po["h"])])
        w = po[[c_ for c_ in ("item_id", "origin", "week", "h", "y") if c_ in po]].reset_index(drop=True)
        wk_parts.append(pd.concat([w, pd.DataFrame(finalize_quantiles(q), columns=QCOLS)], axis=1))
        for k in totals:
            rk = _pool_quantiles(ctot[k].loc[ctot[k]["avail"] <= o, "r"].to_numpy())
            sub = po[po["h"] <= k]
            agg = {"p": ("pred", "sum"), "sc": ("scale", "first"), "n": ("h", "size")}
            if "y" in sub:
                agg["y_total"] = ("y", lambda s: s.sum() if s.notna().all() else np.nan)
            g = sub.groupby("item_id").agg(**agg).reset_index()
            qk = finalize_quantiles(g["p"].to_numpy()[:, None] + g["sc"].to_numpy()[:, None] * rk[None, :])
            t = pd.DataFrame(qk, columns=QCOLS).assign(item_id=g["item_id"], origin=o, k=k)
            t["y_total"] = g["y_total"] if "y_total" in g else np.nan
            tot_parts.append(t)
    wk = pd.concat(wk_parts, ignore_index=True)
    if "y" not in wk:
        wk["y"] = np.nan
    return _order_cols(wk, pd.concat(tot_parts, ignore_index=True))


# ---------------------------------------------------------------- yardımcılar
def _load_weekly() -> pd.DataFrame:
    cfg = load_config()
    w = pd.read_parquet(ROOT / cfg["data"]["weekly_path"])
    w["week"] = pd.to_datetime(w["week"])
    return w


def _point_preds(split: str) -> pd.DataFrame:
    p = pd.read_parquet(RESULTS / f"predictions_{split}.parquet")
    return p[p["model"] == MODEL_NAME].reset_index(drop=True)


def calibration_preds(weekly: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Doğrulama öncesi (2010-05-03..2010-08-23) nokta model tahminleri; yoksa hesaplanıp önbelleğe yazılır."""
    if CALIB_PATH.exists():
        return pd.read_parquet(CALIB_PATH)
    from src.train_model import parallel_backtest

    origins = origins_from_config(weekly["week"], [CALIB_ORIGINS], horizon, 1)
    df = parallel_backtest(weekly, {MODEL_NAME: gbm.final_forecaster()}, origins, horizon)
    df["split"] = "calibration"
    df.to_parquet(CALIB_PATH, index=False)
    return df


def load_calibration_pool(weekly: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Kalibrasyon + doğrulama + test nokta tahminleri (hata havuzu; kullanımda hedef haftası filtrelenir)."""
    return pd.concat([calibration_preds(weekly, horizon), _point_preds("validation"), _point_preds("test")], ignore_index=True)


def select_method(metrics: pd.DataFrame, tol: float = 0.01) -> str:
    """Haftalık doğrulama pinball'ı en düşük yöntem; fark %1'den küçükse kapsama sapması (80/90) küçük olan."""
    w = metrics[metrics["level"] == "weekly"].set_index("method")
    dev = (w["coverage_80"] - 0.8).abs() + (w["coverage_90"] - 0.9).abs()
    best = w["pinball"].idxmin()
    close = w.index[w["pinball"] <= w.loc[best, "pinball"] * (1 + tol)]
    return str(dev.loc[close].idxmin()) if len(close) > 1 else str(best)


def selected_method() -> str:
    """Doğrulamada seçilen yöntem (results/quantile_validation.csv); yoksa 'residual'."""
    path = RESULTS / "quantile_validation.csv"
    if not path.exists():
        return "residual"
    m = pd.read_csv(path)
    return str(m.loc[m["selected"], "method"].iloc[0])


def forecast_next(
    weekly: pd.DataFrame, future: pd.DataFrame, point: np.ndarray | None = None, method: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Son veri haftasından sonraki haftalar için kuantil tahmin (üretim kullanımı).

    future: item_id, week, h. point: future sırasında nokta tahmin (residual yöntemi için). Dönüş: haftalık ve toplam tablo.
    """
    method = method or selected_method()
    origin = weekly["week"].max()
    H = int(future["h"].max())
    if method == "lgbm":
        wk, tot = lgbm_quantile_forecast(weekly, future[["item_id", "week", "h"]], H, FORECAST_TOTALS)
        wk = pd.concat([future[["item_id", "week", "h"]].reset_index(drop=True), pd.DataFrame(wk, columns=QCOLS)], axis=1)
        td = pd.concat(tot.values(), ignore_index=True)
        return wk.assign(origin=origin), td.assign(origin=origin)
    assert point is not None, "residual yöntemi için nokta tahmin gerekli"
    pt = future[["item_id", "week", "h"]].reset_index(drop=True).assign(
        origin=origin, pred=np.asarray(point, float), scale=future["item_id"].map(_naive_scale(weekly)).to_numpy()
    )
    wk, td = residual_quantile_forecast(pt, load_calibration_pool(weekly, H), FORECAST_TOTALS)
    return wk, td.drop(columns="y_total")


def forecast_pool_info(weekly: pd.DataFrame, horizon: int = 4, ks: tuple[int, ...] = (2, 3)) -> dict:
    """Son veri haftasına kadar gözlenmiş hata havuzundan üretim kullanımı için yardımcı bilgiler.

    Dönüş: {"rho": ardışık haftalar arası Gauss kopula korelasyonu, "n_pairs": çift sayısı,
    "total_residuals": {k: k haftalık toplamın ölçekli artıkları}}. rho: aynı origin ve üründe (h, h+1) ölçekli artıklarının
    Spearman korelasyonundan 2 sin(pi * rho_s / 6) ile; [0, 0.95] aralığına kırpılır. Havuz yalnızca hedef haftası
    <= son veri haftası olan satırları içerir (toplamlar için origin + k hafta <= son hafta).
    """
    last = weekly["week"].max()
    c = load_calibration_pool(weekly, horizon).dropna(subset=["y"]).copy()
    c["origin"], c["week"] = pd.to_datetime(c["origin"]), pd.to_datetime(c["week"])
    c = c[c["week"] <= last]
    c["r"] = (c["y"] - c["pred"]) / c["scale"]
    wide = c.pivot_table(index=["origin", "item_id"], columns="h", values="r")
    rhos, ns = [], []
    for h in range(1, int(c["h"].max())):
        if h in wide and h + 1 in wide:
            pair = wide[[h, h + 1]].dropna()
            if len(pair) >= 30:
                rhos.append(pair[h].corr(pair[h + 1], method="spearman"))
                ns.append(len(pair))
    rho_s = float(np.average(rhos, weights=ns)) if rhos else 0.3
    rho = float(np.clip(2.0 * np.sin(np.pi * rho_s / 6.0), 0.0, 0.95))
    tot = {}
    for k in ks:
        g = c[c["h"] <= k].groupby(["origin", "item_id"])
        g = g.agg(y=("y", "sum"), p=("pred", "sum"), n=("h", "size"), sc=("scale", "first"))
        g = g[g["n"] == k].reset_index()
        g = g[g["origin"] + pd.Timedelta(weeks=k) <= last]
        tot[k] = ((g["y"] - g["p"]) / g["sc"]).to_numpy()
    return {"rho": rho, "n_pairs": int(sum(ns)), "total_residuals": tot}


# ---------------------------------------------------------------- aşamalar
def _write(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def run_validation(force: bool = False) -> pd.DataFrame:
    cfg = load_config()
    H, step = cfg["forecast"]["horizon_weeks"], cfg["forecast"]["step_weeks"]
    weekly = _load_weekly()
    origins = origins_from_config(weekly["week"], cfg["backtest"]["validation"], H, step)
    t0 = time.time()
    pool = load_calibration_pool(weekly, H)
    print(f"kalibrasyon havuzu hazır ({time.time() - t0:.0f} sn)", flush=True)
    wk_b, tot_b = residual_quantile_forecast(_point_preds("validation"), pool)
    cp = CACHE / "val_lgbm_weekly.parquet", CACHE / "val_lgbm_total.parquet"
    if force or not all(p.exists() for p in cp):
        t0 = time.time()
        wk_a, tot_a = run_lgbm_quantile(weekly, origins, H)
        _write(wk_a, cp[0]), _write(tot_a, cp[1])
        print(f"lgbm kuantil doğrulama: {time.time() - t0:.0f} sn", flush=True)
    wk_a, tot_a = pd.read_parquet(cp[0]), pd.read_parquet(cp[1])
    m = pd.concat([metrics_table("lgbm", wk_a, tot_a), metrics_table("residual", wk_b, tot_b)], ignore_index=True)
    best = select_method(m)
    m["selected"] = m["method"] == best
    RESULTS.mkdir(exist_ok=True)
    m.round(4).to_csv(RESULTS / "quantile_validation.csv", index=False)
    print(m.round(4).to_string(index=False))
    print(f"Seçilen yöntem (doğrulama): {best}")
    return m


def run_test() -> pd.DataFrame:
    cfg = load_config()
    H, step = cfg["forecast"]["horizon_weeks"], cfg["forecast"]["step_weeks"]
    weekly = _load_weekly()
    method = selected_method()
    origins = origins_from_config(weekly["week"], cfg["backtest"]["test"], H, step)
    t0 = time.time()
    if method == "lgbm":
        wk, tot = run_lgbm_quantile(weekly, origins, H)
    else:
        wk, tot = residual_quantile_forecast(_point_preds("test"), load_calibration_pool(weekly, H))
    _write(wk, RESULTS / "quantile_predictions_test.parquet")
    _write(tot, RESULTS / "quantile_total_test.parquet")
    m = metrics_table(method, wk, tot)
    m.round(4).to_csv(RESULTS / "quantile_test.csv", index=False)
    print(m.round(4).to_string(index=False))
    print(f"test ({method}): {time.time() - t0:.0f} sn")
    make_figure(wk, weekly)
    return m


def make_figure(wk: pd.DataFrame, weekly: pd.DataFrame, path=None) -> None:
    """4 ürün için test haftalarında gerçek talep, h=1 medyan ve %80 / %90 tahmin aralıkları."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = path or ROOT / "reports" / "figures" / "tahmin_araligi.png"
    h1 = wk[wk["h"] == 1]
    tot = h1.groupby("item_id")["y"].sum().sort_values(ascending=False)
    items = [tot.index[int(len(tot) * f)] for f in (0.05, 0.35, 0.65, 0.92)]
    desc = None
    ip = ROOT / load_config()["data"]["items_path"]
    if ip.exists():
        desc = pd.read_parquet(ip).set_index("item_id")["description"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), dpi=150, sharex=True)
    c90, c80, line, act = "#BFD9EE", "#7FB3D9", "#0072B2", "#D55E00"
    for ax, item in zip(axes.ravel(), items):
        d = h1[h1["item_id"] == item].sort_values("week")
        ax.fill_between(d["week"], d["q05"], d["q95"], color=c90, label="%90 aralık (q05-q95)")
        ax.fill_between(d["week"], d["q10"], d["q90"], color=c80, label="%80 aralık (q10-q90)")
        ax.plot(d["week"], d["q50"], color=line, lw=2, label="Medyan tahmin (h=1)")
        ax.plot(d["week"], d["y"], color=act, lw=1.6, marker="o", ms=4, label="Gerçek talep")
        name = f" - {str(desc.get(item, ''))[:30]}" if desc is not None else ""
        ax.set_title(f"{item}{name}", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Haftalık talep (adet)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Test dönemi: haftalık talep ve olasılıksal tahmin aralıkları (1 hafta ilerisi)", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["validation", "test"], default="validation")
    ap.add_argument("--force", action="store_true", help="doğrulamada lgbm önbelleğini yeniden hesapla")
    a = ap.parse_args()
    run_validation(a.force) if a.stage == "validation" else run_test()


if __name__ == "__main__":
    main()
