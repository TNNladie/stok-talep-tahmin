from lib import *
from lib import _agg
base, P = load(); C = pd.read_parquet("l2_components.parquet"); fold = base.fold.to_numpy()
LAMS = [1.0, 1.1, 1.25]
ws = [(a/10, b/10, (10-a-b)/10) for a in range(11) for b in range(11-a)]
def l2(l): return C.B.to_numpy() + l * C.U.to_numpy()
# önbellek: her (lam,w) için kat satırları
cand = {}
for l in LAMS:
    for w in ws:
        cand[(l, w)] = fold_rows(base, w[0]*P["l1"] + w[1]*l2(l) + w[2]*P["l3"])
def stats(rows, folds):
    r = [rows[i] for i in folds]; return _agg(r)
def viol(rows, folds):
    q = [f for f in folds if f in GR["q4"]]; s = [f for f in folds if f in GR["summer"]]; v = 0
    for g in (q, s):
        a = stats(rows, g); v += max(0, 0.9 - a["Bias"]) + max(0, a["Bias"] - 1.1) + max(0, a["WEEK_STORE_WAPE"] - 22) / 100
    return v
out = []
for l in LAMS:
    for w in ws:
        s = summ(cand[(l, w)]); out.append(dict(lam=l, w1=w[0], w2=w[1], w3=w[2], B=s["Bias"], B_q4=s["q4"]["Bias"], B_su=s["summer"]["Bias"], W28=s["WAPE_28g"], W28_q4=s["q4"]["WAPE_28g"], W28_su=s["summer"]["WAPE_28g"],
                        WK=s["WEEK_STORE_WAPE"], WK_q4=s["q4"]["WEEK_STORE_WAPE"], WK_su=s["summer"]["WEEK_STORE_WAPE"], MAE=s["MAE"], feas=feasible(s)))
G = pd.DataFrame(out); G.to_csv("lam_grid.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("L2 saf (w=0,1,0) her lam:"); print(G[(G.w2 == 1.0)].round(3))
print("fizibil, W28'e göre:"); print(G[G.feas].sort_values("W28").head(20).round(3))
for l in LAMS:
    print("lam", l, "en iyi fizibil"); print(G[(G.lam == l) & G.feas].sort_values("W28").head(4).round(3))
# LOFO
def lofo(lams, fixed_w=None):
    res = []
    for f in range(6):
        tr = [i for i in range(6) if i != f]
        best = None
        for l in lams:
            for w in (ws if fixed_w is None else [fixed_w]):
                rows = cand[(l, w)]; v = viol(rows, tr); w28 = stats(rows, tr)["WAPE_28g"]
                key = (round(v, 6), w28)
                if best is None or key < best[0]: best = (key, l, w)
        _, l, w = best; r = cand[(l, w)][f]
        res.append(dict(fold=f, lam=l, w=w, Bias=r["Bias"], W28=r["WAPE_28g"], WK=r["WEEK_STORE_WAPE"], MAE=r["MAE"]))
    return pd.DataFrame(res)
for nm, kw in [("L2 lam=1.25 sabit (karşılaştırma)", dict(lams=[1.25], fixed_w=(0, 1.0, 0))), ("L2 lam seç (w=L2)", dict(lams=LAMS, fixed_w=(0, 1.0, 0))),
               ("w seç, lam=1.25", dict(lams=[1.25])), ("w ve lam seç", dict(lams=LAMS))]:
    R = lofo(**kw); print("\nLOFO:", nm); print(R.round(3)); print("ort Bias %.3f W28 %.2f WK %.2f MAE %.2f" % (R.Bias.mean(), R.W28.mean(), R.WK.mean(), R.MAE.mean()))
    R.to_csv("lofo_" + nm.split()[0] + str(len(kw)) + ".csv", index=False)
