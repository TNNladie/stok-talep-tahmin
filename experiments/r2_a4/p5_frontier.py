"""Pareto: (MAE, WAPE_28g) ödünleşimi. Kural: eğitim katlarında WAPE_28g <= HEDEF olanlar arasında MAE'yi en küçük yap; LOFO."""
import sys
sys.argv = [sys.argv[0], "val"]
exec(open(Path(__file__).parent / "p4_combo.py").read().split("KS = np.round")[0]) if False else None
from lib import *
from lib import _key
import importlib.util
# p4_combo içindeki yardımcıları yeniden kullan (rapor kısmı çalışmasın diye kaynağı kesiyoruz)
src_txt = open(Path(__file__).parent / "p4_combo.py").read().split("KS = np.round")[0]
exec(src_txt)

# günlük poisson tahminleri (hizalı)
def poi_daily(cut, name="poi_cNone"):
    return pd.read_parquet(_key(name, cut)).rename(columns={"pred": "poi"})
for i, (m, T) in enumerate(folds):
    m2 = m.merge(poi_daily(cuts[i]), on=["item_id", "date"])
    folds[i] = (m2, T)

KS = np.round(np.arange(0.6, 1.8001, 0.05), 3)
cands = []   # (ad, fn(fold_idx,k)->pred)
TS = {"poiN": lambda T: T["poi_cNone"], "poiN+ma": lambda T: (T["poi_cNone"] + T["ma28"]) / 2,
      "avg3N": lambda T: (T["poi_cNone"] + T["ma28"] + T["tot_tw"]) / 3, "ma28": lambda T: T["ma28"]}
for sn, s in TS.items():
    for beta in (1.0, 0.8, 0.6, 0.4):
        cands.append((f"A:{sn}|beta={beta}", lambda f, k, s=s, beta=beta: allot(folds[f][0], s(folds[f][1]) * k, beta)))
for a in (0.0, 0.25, 0.5, 0.75):
    cands.append((f"B:{a:.2f}final+{1-a:.2f}poi", lambda f, k, a=a: k * (a * folds[f][0]["final"] + (1 - a) * folds[f][0]["poi"]).to_numpy()))
    cands.append((f"C:{a:.2f}final+{1-a:.2f}poi, w/med0.2", None))
cands = [c for c in cands if c[1] is not None]
cache = {}
for name, fn in cands:
    for k in KS:
        cache[(name, k)] = np.array([fold_metrics(folds[f][0], fn(f, k)) for f in range(len(folds))])
rows = []
for name, _ in cands:
    for tgt in (36.0, 38.0, 39.0):
        held = []
        for f in range(len(folds)):
            tr = [i for i in range(len(folds)) if i != f]
            ok = [k for k in KS if cache[(name, k)][tr, 1].mean() <= tgt]
            kb = min(ok, key=lambda k: cache[(name, k)][tr, 0].mean()) if ok else min(KS, key=lambda k: cache[(name, k)][tr, 1].mean())
            held.append(cache[(name, kb)][f])
        held = np.array(held).mean(axis=0)
        ok = [k for k in KS if cache[(name, k)][:, 1].mean() <= tgt]
        ka = min(ok, key=lambda k: cache[(name, k)][:, 0].mean()) if ok else min(KS, key=lambda k: cache[(name, k)][:, 1].mean())
        a = cache[(name, ka)].mean(axis=0)
        rows.append(dict(cand=name, tgt=tgt, k_all=ka, ok=bool(ok), MAE_in=a[0], W28_in=a[1], Bias_in=a[2], MAE_lofo=held[0], W28_lofo=held[1], Bias_lofo=held[2]))
r = pd.DataFrame(rows).round(3)
r.to_csv(Path(__file__).parent / "frontier_val.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(r.sort_values(["tgt", "MAE_lofo"]).to_string())
