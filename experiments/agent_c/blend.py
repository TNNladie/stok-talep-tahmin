"""Ajan C — harman / ölçek / istifleme analizi (yalnızca önbellekten, yeniden eğitim yok).

Her yöntem ailesi için:
  * val_MAE: aile parametreleri (ağırlık, ölçek) 3 doğrulama katının ORTALAMA MAE'sini
    minimize edecek şekilde seçilir ve aynı katlarda raporlanır (iyimser).
  * LOFO_MAE: parametreler 2 katta seçilip dışarıda bırakılan 3. katta ölçülür, 3 kat ortalaması
    (dürüst, iç içe tahmin; aşırı uyum göstergesi). Son yöntem seçimi buna göre yapılır.
Izgaralar: ağırlık adımı 0.1 (simpleks), ölçek 0.50..1.20 adım 0.05.
Çıktı: experiments/agent_c/val_results.csv
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.harness import cutoffs, load_daily  # noqa: E402
from src.evaluation.segments import classify  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
SEEDS = ["lgbm_s42", "lgbm_s1", "lgbm_s2", "lgbm_s3", "lgbm_s4"]
SCALES = np.round(np.arange(0.50, 1.2001, 0.05), 2)


def load(split, members):
    base = None
    for m in members:
        d = pd.read_parquet(CACHE / f"{split}_{m}.parquet").rename(columns={"pred": m})
        base = d if base is None else base.merge(d[["item_id", "date", "fold", m]], on=["item_id", "date", "fold"])
    return base


def add_context(df, split):
    daily = load_daily()
    df = df.merge(daily[["item_id", "date", "is_open"]], on=["item_id", "date"], how="left")
    segs = []
    for i, cut in enumerate(cutoffs(daily, split)):   # segment yalnızca kat öncesi geçmişten
        s = classify(daily[daily["date"] <= cut])[["item_id", "segment"]].assign(fold=i)
        segs.append(s)
    return df.merge(pd.concat(segs), on=["item_id", "fold"], how="left")


def fold_metrics(y, p, fold):
    """Kat bazında MAE ve WAPE (harness ile aynı: önce kat içi, sonra kat ortalaması)."""
    maes, wapes = [], []
    for f in np.unique(fold):
        m = fold == f
        e = np.abs(y[m] - p[m])
        maes.append(e.mean())
        wapes.append(e.sum() / y[m].sum() * 100)
    return np.array(maes), np.array(wapes)


def simplex(k, step=0.1):
    n = int(round(1 / step))
    out = [np.array(c) / n for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n]
    return np.array(out)


class Ctx:
    def __init__(self, df):
        self.df = df
        self.y = df["qty"].to_numpy(float)
        self.fold = df["fold"].to_numpy()
        self.open = df["is_open"].to_numpy(float)
        self.seg = df["segment"].to_numpy()
        self.folds = np.unique(self.fold)


# ---------- aileler: fit(ctx, mask) -> params ; predict(ctx, params) -> pred ----------
def mean_fold_mae(err, fold, mask):
    """err: (n, C) mutlak hata; mask: kullanılacak satırlar. Dönüş: (C,) kat-ortalama MAE."""
    fs = np.unique(fold[mask])
    return np.mean([err[mask & (fold == f)].mean(axis=0) for f in fs], axis=0)


class Blend:
    """Sabit üyelerin simpleks ağırlıklı ortalaması x global ölçek; sonuç * is_open."""

    def __init__(self, name, members, scale=True, step=0.1):
        self.name, self.members, self.scale, self.step = name, members, scale, step
        self.W = simplex(len(members), step) if len(members) > 1 else np.ones((1, 1))
        self.S = SCALES if scale else np.array([1.0])

    def _cands(self, ctx):
        P = ctx.df[self.members].to_numpy(float)
        base = (P @ self.W.T) * ctx.open[:, None]                     # (n, nW)
        return base

    def fit(self, ctx, mask):
        base = self._cands(ctx)
        best = (np.inf, None)
        for s in self.S:
            sc = mean_fold_mae(np.abs(ctx.y[:, None] - s * base), ctx.fold, mask)
            j = int(np.argmin(sc))
            if sc[j] < best[0] - 1e-12:
                best = (sc[j], (self.W[j], s))
        return best[1]

    def predict(self, ctx, params):
        w, s = params
        return s * (ctx.df[self.members].to_numpy(float) @ w) * ctx.open

    def describe(self, params):
        w, s = params
        ws = ", ".join(f"{m}={x:.1f}" for m, x in zip(self.members, w) if x > 0)
        return f"{ws}; olcek={s:.2f}"


class Fixed:
    """Sabit ağırlıklı harman (seçilecek parametre yok)."""

    def __init__(self, name, members, weights):
        self.name, self.members, self.w = name, members, np.asarray(weights, float)

    def fit(self, ctx, mask):
        return (self.w, 1.0)

    def predict(self, ctx, params):
        return (ctx.df[self.members].to_numpy(float) @ self.w) * ctx.open

    def describe(self, params):
        return ", ".join(f"{m}={x:.2f}" for m, x in zip(self.members, self.w))


class BlendThenSeg:
    """Önce simpleks ağırlıklar (global ölçeksiz), sonra segment ölçeği — ikisi de aynı maskede
    seçilir, yani LOFO tam iç içedir."""

    def __init__(self, name, members):
        self.name, self.members = name, members
        self.blend = Blend(name, members, scale=False)

    def fit(self, ctx, mask):
        w, _ = self.blend.fit(ctx, mask)
        cs = SegScale(self.name, self.members, w).fit(ctx, mask)
        return (w, cs)

    def predict(self, ctx, params):
        w, cs = params
        return SegScale(self.name, self.members, w).predict(ctx, cs)

    def describe(self, params):
        w, cs = params
        return (", ".join(f"{m}={x:.1f}" for m, x in zip(self.members, w) if x > 0) + "; segment olcegi: "
                + ", ".join(f"{k}={v:.2f}" for k, v in sorted(cs.items())))


class SegScale:
    """Verilen harmanın üstüne segment (smooth/erratic/intermittent/lumpy) bazlı ölçek."""

    def __init__(self, name, members, weights):
        self.name, self.members, self.w = name, members, np.asarray(weights, float)

    def fit(self, ctx, mask):
        base = (ctx.df[self.members].to_numpy(float) @ self.w) * ctx.open
        cs = {}
        for sg in np.unique(ctx.seg):
            m = ctx.seg == sg
            # segmentlere ayrılabilir amaç: kat başına (segment mutlak hata toplamı / kat satır sayısı)
            sc = []
            for s in SCALES:
                e = np.abs(ctx.y - s * base) * m
                sc.append(mean_fold_mae(e[:, None], ctx.fold, mask)[0])
            cs[sg] = float(SCALES[int(np.argmin(sc))])
        return cs

    def predict(self, ctx, cs):
        base = (ctx.df[self.members].to_numpy(float) @ self.w) * ctx.open
        return base * np.array([cs.get(s, 1.0) for s in ctx.seg])

    def describe(self, cs):
        return "agirlik sabit; " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(cs.items()))


class LADStack:
    """İstifleme: negatif olmayan katsayılı, sabitsiz doğrusal meta-model, mutlak hata (LAD) ile
    linprog'la çözülür. LOFO'da kat k'nın katsayıları yalnızca diğer katlardan öğrenilir."""

    def __init__(self, name, members):
        self.name, self.members = name, members

    def fit(self, ctx, mask):
        m = mask & (ctx.open > 0)
        X = ctx.df.loc[m, self.members].to_numpy(float)
        y = ctx.y[m]
        n, k = X.shape
        # değişkenler: beta(k) >=0, u(n)>=0, v(n)>=0 ; X beta + u - v = y ; min sum(u+v)
        c = np.r_[np.zeros(k), np.ones(2 * n)]
        A = np.hstack([X, np.eye(n), -np.eye(n)])
        r = linprog(c, A_eq=A, b_eq=y, bounds=[(0, None)] * (k + 2 * n), method="highs")
        return r.x[:k]

    def predict(self, ctx, beta):
        return (ctx.df[self.members].to_numpy(float) @ beta) * ctx.open

    def describe(self, beta):
        return ", ".join(f"{m}={b:.3f}" for m, b in zip(self.members, beta))


def assess(ctx, fam):
    allmask = np.ones(len(ctx.y), bool)
    params = fam.fit(ctx, allmask)
    p = fam.predict(ctx, params)
    mae, wape = fold_metrics(ctx.y, p, ctx.fold)
    lofo = []
    for f in ctx.folds:
        pr = fam.fit(ctx, ctx.fold != f)
        pf = fam.predict(ctx, pr)
        m = ctx.fold == f
        lofo.append(np.abs(ctx.y[m] - pf[m]).mean())
    return {"yontem": fam.name, "val_MAE": mae.mean(), "val_WAPE": wape.mean(),
            "LOFO_MAE": float(np.mean(lofo)), "kat_MAE": np.round(mae, 3).tolist(),
            "LOFO_kat": np.round(lofo, 3).tolist(), "parametre": fam.describe(params), "_params": params}


def main():
    members = SEEDS + ["xgb", "lgbm_q50", "lgbm_l1", "ma28", "ma28_open", "med28_open"]
    df = add_context(load("val", members), "val")
    df["lgbm_bag3"] = df[SEEDS[:3]].mean(axis=1)
    df["lgbm_bag5"] = df[SEEDS].mean(axis=1)
    ctx = Ctx(df)
    rows = []

    # Tekil üyeler (ölçeksiz). ma28 harness'taki gibi ham (kapalı gün sıfırlanmadan).
    for m in members + ["lgbm_bag3", "lgbm_bag5"]:
        p = df[m].to_numpy(float)
        mae, wape = fold_metrics(ctx.y, p, ctx.fold)
        rows.append({"yontem": f"tekil: {m}", "val_MAE": mae.mean(), "val_WAPE": wape.mean(),
                     "LOFO_MAE": mae.mean(), "kat_MAE": np.round(mae, 3).tolist(), "LOFO_kat": None,
                     "parametre": "-"})

    B = "lgbm_bag5"
    fams = [
        Fixed("bag5 + XGB 50/50 (sabit)", [B, "xgb"], [0.5, 0.5]),
        Fixed("lgbm_s42 + XGB 50/50 (sabit)", ["lgbm_s42", "xgb"], [0.5, 0.5]),
        Fixed("bag5 + XGB + MA28 esit (sabit)", [B, "xgb", "ma28"], [1/3, 1/3, 1/3]),
        Blend("bag5 + XGB (agirlik)", [B, "xgb"], scale=False),
        Blend("bag5 + XGB + MA28 (agirlik)", [B, "xgb", "ma28"], scale=False),
        Blend("bag5 + XGB + MA28open (agirlik)", [B, "xgb", "ma28_open"], scale=False),
        Blend("bag5 + q50 (agirlik)", [B, "lgbm_q50"], scale=False),
        Blend("bag5 + med28open (agirlik)", [B, "med28_open"], scale=False),
        Blend("lgbm_s42 x olcek", ["lgbm_s42"]),
        Blend("bag5 x olcek", [B]),
        Blend("XGB x olcek", ["xgb"]),
        Blend("q50 x olcek", ["lgbm_q50"]),
        Blend("bag5 + XGB (agirlik) x olcek", [B, "xgb"]),
        Blend("bag5 + XGB + MA28 (agirlik) x olcek", [B, "xgb", "ma28"]),
        Blend("bag5 + XGB + MA28open (agirlik) x olcek", [B, "xgb", "ma28_open"]),
        Blend("bag5 + q50 (agirlik) x olcek", [B, "lgbm_q50"]),
        Blend("bag5 + L1 (agirlik) x olcek", [B, "lgbm_l1"]),
        Blend("bag5 + med28open (agirlik) x olcek", [B, "med28_open"]),
        Blend("bag5 + q50 + med28open (agirlik) x olcek", [B, "lgbm_q50", "med28_open"]),
        Blend("bag5 + XGB + q50 + med28open (agirlik) x olcek", [B, "xgb", "lgbm_q50", "med28_open"]),
        Blend("bag5 + XGB + q50 + MA28open + med28open x olcek", [B, "xgb", "lgbm_q50", "ma28_open", "med28_open"]),
        SegScale("bag5 x segment olcegi", [B], [1.0]),
        BlendThenSeg("bag5 + med28open (agirlik) x segment olcegi", [B, "med28_open"]),
        LADStack("Istif (LAD, >=0): bag5, XGB, q50, MA28open, med28open", [B, "xgb", "lgbm_q50", "ma28_open", "med28_open"]),
        LADStack("Istif (LAD, >=0): bag5, XGB, MA28", [B, "xgb", "ma28"]),
    ]
    results = {}
    for fam in fams:
        r = assess(ctx, fam)
        results[fam.name] = (fam, r)
        rows.append({k: v for k, v in r.items() if k != "_params"})
        print(f"{fam.name:<58} val={r['val_MAE']:.3f} LOFO={r['LOFO_MAE']:.3f} {r['parametre']}", flush=True)


    # Duyarlılık: bag5 + med28open ağırlığı (ölçeksiz) — katlar arası ne kadar düz?
    print("\nDuyarlilik  w(med28open) -> val MAE (kat MAE)")
    sens = []
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        p = ((1 - w) * df[B] + w * df["med28_open"]).to_numpy() * ctx.open
        mae, _ = fold_metrics(ctx.y, p, ctx.fold)
        sens.append({"w_med28open": w, "val_MAE": round(mae.mean(), 3), "kat_MAE": np.round(mae, 3).tolist()})
        print(f"  {w:.1f}  {mae.mean():.3f}  {np.round(mae, 3).tolist()}")
    pd.DataFrame(sens).to_csv(HERE / "sensitivity_med28open.csv", index=False)

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "val_results.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 100)
    print(out[["yontem", "val_MAE", "val_WAPE", "LOFO_MAE", "kat_MAE", "LOFO_kat"]].round(3).to_string())


if __name__ == "__main__":
    main()
