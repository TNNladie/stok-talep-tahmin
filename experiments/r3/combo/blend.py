import itertools, json
from lib import *
base, P = load()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
# yeniden üretim
for k in P:
    s = summ(fold_rows(base, P[k]))
    print(k, round(s["Bias"],3), round(s["q4"]["Bias"],3), round(s["summer"]["Bias"],3), round(s["WAPE_28g"],1), round(s["q4"]["WAPE_28g"],1), round(s["summer"]["WAPE_28g"],1),
          round(s["WEEK_STORE_WAPE"],1), round(s["q4"]["WEEK_STORE_WAPE"],1), round(s["summer"]["WEEK_STORE_WAPE"],1), round(s["MAE"],2))
def row(name, pred, **kw):
    s = summ(fold_rows(base, pred))
    r = dict(name=name, **kw, MAE=s["MAE"], B=s["Bias"], B_q4=s["q4"]["Bias"], B_su=s["summer"]["Bias"], W28=s["WAPE_28g"], W28_q4=s["q4"]["WAPE_28g"], W28_su=s["summer"]["WAPE_28g"],
             WK=s["WEEK_STORE_WAPE"], WK_q4=s["q4"]["WEEK_STORE_WAPE"], WK_su=s["summer"]["WEEK_STORE_WAPE"], feas=feasible(s))
    return r
rows = []
ws = [(a/10, b/10, (10-a-b)/10) for a in range(11) for b in range(11-a)]
for w in ws:
    rows.append(row("lin", w[0]*P["l1"]+w[1]*P["l2"]+w[2]*P["l3"], w1=w[0], w2=w[1], w3=w[2]))
# seviye/şekil
for lv, sh in itertools.permutations(["l1", "l2", "l3"], 2):
    rows.append(row("lvl_shape", shape_combine(base, P[lv], P[sh]), lvl=lv, shape=sh))
# seviye = harman, şekil = tek hat
for w in ws:
    lvl = w[0]*P["l1"]+w[1]*P["l2"]+w[2]*P["l3"]
    for sh in ("l1", "l2", "l3"):
        rows.append(row("lvlblend_shape", shape_combine(base, lvl, P[sh]), w1=w[0], w2=w[1], w3=w[2], shape=sh))
R = pd.DataFrame(rows); R.to_csv("blend_grid.csv", index=False)
cols = ["name","w1","w2","w3","lvl","shape","MAE","B","B_q4","B_su","W28","W28_q4","W28_su","WK","WK_q4","WK_su","feas"]
print(R[cols].query("name!='lin'").query("name=='lvl_shape'").round(3))
print("single:"); print(R[(R.name=="lin")&((R[["w1","w2","w3"]].max(axis=1))==1)][cols].round(3))
F = R[R.feas].sort_values("W28"); print("feasible n=", len(F)); print(F[cols].head(25).round(3))
print("best linear feasible"); print(R[(R.name=="lin")&R.feas].sort_values("W28")[cols].head(12).round(3))
print("unconstrained best W28"); print(R.sort_values("W28")[cols].head(8).round(3))
