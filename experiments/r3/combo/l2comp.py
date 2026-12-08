import sys
from lib import *
from experiments.r3.harness_v2 import load_daily, H
from experiments.r3.l2 import model as M
daily = load_daily(); base, P = load()
B = np.zeros(len(base)); U = np.zeros(len(base))
for i, cut in enumerate(CUT):
    fut = daily[(daily.date > cut) & (daily.date <= cut + pd.Timedelta(days=H))]
    full = pd.concat([daily[daily.date <= cut], fut.assign(qty=np.nan, price=np.nan)], ignore_index=True)
    b = M.predict_base(full, cut, H); u = M.predict_bulk(full, cut, H)
    idx = (base.fold == i).to_numpy(); k = base[idx][["item_id", "date"]]
    B[idx] = k.merge(b, on=["item_id", "date"], how="left")["pred"].to_numpy(); U[idx] = k.merge(u, on=["item_id", "date"], how="left")["pred"].to_numpy()
    print(i, flush=True)
assert np.isfinite(B).all() and np.isfinite(U).all()
print("max|B+1.25U - l2|", np.abs(B + 1.25 * U - P["l2"]).max())
pd.DataFrame({"B": B, "U": U}).to_parquet("l2_components.parquet")
