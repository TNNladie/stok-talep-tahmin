"""Hibrit varyant ızgarası (dev, 6 kat). Metrikler harness_v2._fold_metrics/_agg ile."""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from experiments.r3.harness_v2 import _fold_metrics, _agg
HERE = Path(__file__).parent
R3 = HERE.parent

def hybrid_fold(L2, ET, shares_other, a_mode, a, shape_src, MA=None):
    """Tek kat. L2/ET: DataFrame[item_id,date,pred]. Döner pred (L2 ile aynı sıra)."""
    base = L2[["item_id", "date"]].copy()
    tl = L2.groupby("item_id")["pred"].sum(); te = ET.groupby("item_id")["pred"].sum()
    S = tl.sum()
    items = tl.index
    if a_mode == "share":      # H1/H2: a = ET payı ağırlığı
        pl, pe = tl / tl.sum(), te.reindex(items) / te.sum()
        p = a * pe + (1 - a) * pl
        T = S * p
    elif a_mode == "geo":      # H3 geometrik
        w = (te.reindex(items).clip(lower=1e-9) ** a) * (tl.clip(lower=1e-9) ** (1 - a)); T = S * w / w.sum()
    elif a_mode == "arith":    # H3 aritmetik (seviye) + yeniden ölçek
        w = a * te.reindex(items) + (1 - a) * tl; T = S * w / w.sum()
    elif a_mode == "other":    # H4: a ağırlıklı başka kaynak payı (MA/L3); shares_other = seri
        po = shares_other.reindex(items) / shares_other.reindex(items).sum()
        T = S * (a * po + (1 - a) * tl / tl.sum())
    src = L2 if shape_src == "l2" else ET
    sp = src["pred"].clip(lower=0)
    tot = sp.groupby(src["item_id"]).transform("sum")
    n = sp.groupby(src["item_id"]).transform("size")
    shp = np.where(tot > 0, sp / tot.where(tot > 0, 1), 1.0 / n)   # günlük pay (Σ=1)
    out = src[["item_id", "date"]].copy(); out["pred"] = shp * src["item_id"].map(T).to_numpy()
    return base.merge(out, on=["item_id", "date"], how="left")["pred"].to_numpy()

def main():
    L2 = pd.read_parquet(R3 / "l2" / "dev_preds.parquet"); L3 = pd.read_parquet(R3 / "l3" / "dev_preds.parquet")
    ET = pd.read_parquet(HERE / "cache" / "ensemble_total_dev.parquet"); MA = pd.read_parquet(HERE / "cache" / "ma28_dev.parquet")
    key = ["item_id", "date", "fold"]
    for X in (ET, MA, L3):
        assert len(X) == len(L2) and (X.sort_values(key)[["qty"]].to_numpy() == L2.sort_values(key)[["qty"]].to_numpy()).all()
    cuts = {i: c for i, c in ET.groupby("fold")["cut"].first().items()}
    specs = [("L2_pure", None, None, None, None)]
    specs.append(("ET_pure", "ET", None, None, None))
    for sh in ("l2", "et"):
        specs += [(f"H1_shape{sh}", "share", 1.0, sh, None)]
        specs += [(f"H2_a{a}_shape{sh}", "share", a, sh, None) for a in (0.25, 0.5, 0.75)]
        specs += [(f"H3geo_a{a}_shape{sh}", "geo", a, sh, None) for a in (0.25, 0.5, 0.75)]
        specs += [(f"H3ar_a{a}_shape{sh}", "arith", a, sh, None) for a in (0.25, 0.5, 0.75)]
        specs += [(f"H4ma_a{a}_shape{sh}", "other", a, sh, "ma") for a in (0.5, 1.0)]
        specs += [(f"H4l3_a{a}_shape{sh}", "other", a, sh, "l3") for a in (0.5, 1.0)]
    rows, foldrows, allpred = [], [], {}
    for name, mode, a, sh, oth in specs:
        fr, preds = [], []
        for f in range(6):
            l2 = L2[L2.fold == f].reset_index(drop=True); et = ET[ET.fold == f].reset_index(drop=True)
            if name == "L2_pure": p = l2["pred"].to_numpy()
            elif name == "ET_pure": p = l2[["item_id", "date"]].merge(et[["item_id", "date", "pred"]], on=["item_id", "date"])["pred"].to_numpy()
            else:
                so = None
                if oth == "ma": so = MA[MA.fold == f].groupby("item_id")["pred"].sum()
                if oth == "l3": so = L3[L3.fold == f].groupby("item_id")["pred"].sum()
                p = hybrid_fold(l2[["item_id", "date", "pred"]], et[["item_id", "date", "pred"]], so, mode, a, sh)
            m = l2[["item_id", "date", "qty"]].assign(pred=p)
            assert m["pred"].notna().all()
            fr.append(_fold_metrics(m, cuts[f])); preds.append(m.assign(fold=f))
        res = _agg(fr); q4 = _agg(fr[:3]); su = _agg(fr[3:])
        row = {"name": name}
        for g, r in (("all", res), ("q4", q4), ("su", su)):
            for k in ("Bias", "WAPE_28g", "WEEK_STORE_WAPE", "MAE"): row[f"{g}_{k}"] = r[k]
        row["feas"] = bool(0.9 <= q4["Bias"] <= 1.1 and 0.9 <= su["Bias"] <= 1.1 and q4["WEEK_STORE_WAPE"] <= 22 and su["WEEK_STORE_WAPE"] <= 22)
        rows.append(row)
        for i, r in enumerate(fr): foldrows.append({"name": name, "fold": i, **{k: r[k] for k in ("Bias", "WAPE_28g", "WEEK_STORE_WAPE", "MAE")}})
        allpred[name] = pd.concat(preds, ignore_index=True)
    R = pd.DataFrame(rows); F = pd.DataFrame(foldrows)
    R.to_csv(HERE / "variants.csv", index=False); F.to_csv(HERE / "variants_folds.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 100)
    print(R.round(3).to_string())
    # LOFO: kat f dışarıda -> kalan 5 katta kısıtlar (tüm-kat ort Bias 0.9-1.1, WEEK<=22) + min W28 -> f'de ölç
    out = []
    names = R["name"].tolist()
    for f in range(6):
        rest = F[F.fold != f].groupby("name").mean(numeric_only=True)
        ok = rest[(rest.Bias.between(0.9, 1.1)) & (rest.WEEK_STORE_WAPE <= 22)]
        pick = ok["WAPE_28g"].idxmin() if len(ok) else "L2_pure"
        cand = ok["WAPE_28g"]
        if len(cand) and (cand.min() > rest.loc["L2_pure", "WAPE_28g"] - 0.5 and rest.loc["L2_pure"].Bias >= 0.9): pick = "L2_pure"
        v = F[(F.name == pick) & (F.fold == f)].iloc[0]; l = F[(F.name == "L2_pure") & (F.fold == f)].iloc[0]
        out.append({"fold": f, "pick": pick, "W28": v.WAPE_28g, "W28_L2": l.WAPE_28g, "Bias": v.Bias, "WEEK": v.WEEK_STORE_WAPE, "WEEK_L2": l.WEEK_STORE_WAPE})
    O = pd.DataFrame(out); print(O.round(3).to_string()); print(O[["W28", "W28_L2", "Bias", "WEEK", "WEEK_L2"]].mean().round(3))
    O.to_csv(HERE / "lofo.csv", index=False)
    import pickle; pickle.dump(allpred, open(HERE / "cache" / "allpred.pkl", "wb"))
main()
