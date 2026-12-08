"""Son doğrulama (dev): model.predict ile yeniden ölç, dev_preds.parquet yaz, sızıntı testi."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from experiments.r3.harness_v2 import load_daily, evaluate_v2, show_v2, show_goal
from experiments.r3.l3 import model, lib

daily = load_daily()
res = evaluate_v2(daily, model.predict, "dev", "l3_total")
print(show_v2(res)); [print("  ", g, show_goal(res, g)) for g in (None, "q4", "summer")]
p = res["_preds"][["item_id", "date", "qty", "fold"]].copy()
p["pred"] = res["_preds"]["pred"]
p[["item_id", "date", "qty", "pred", "fold"]].to_parquet(Path(__file__).parent / "dev_preds.parquet")

# ---- sızıntı testi: kesim sonrası qty/price'ı boz, çıktı değişmemeli (50 ürünlük df ve top150 tablosu)
cut = pd.Timestamp("2011-07-22")
hist = daily[daily["date"] <= cut]; fut = daily[(daily["date"] > cut) & (daily["date"] <= cut + pd.Timedelta(days=28))]
mk = lambda f: pd.concat([hist, f.assign(price=np.nan)], ignore_index=True)
df_a = mk(fut.assign(qty=np.nan))
rng = np.random.default_rng(0)
df_b = mk(fut.assign(qty=rng.uniform(0, 5000, len(fut))))              # bozulmuş gelecek qty
t150 = lib.load_table(150).copy()
bad = t150.copy(); m = bad["date"] > cut
bad.loc[m, "qty"] = rng.uniform(0, 5000, m.sum()); bad.loc[m, "price"] = 99.0
for name, fn in (("total", model.predict), ("total+store", model.predict_store_features), ("daily", model.predict_daily_variant)):
    lib._CACHE.clear(); lib._TABLES[150] = t150
    a = fn(df_a, cut, 28)
    lib._CACHE.clear(); lib._TABLES[150] = bad
    b = fn(df_b, cut, 28)
    d = np.abs(a["pred"].to_numpy() - b["pred"].to_numpy()).max()
    print(f"SIZINTI TESTI {name}: kesim sonrası qty (50 ürün + top150) bozuldu -> max |fark| = {d:.3e}", "GEÇTİ" if d < 1e-9 else "KALDI")
lib._TABLES[150] = t150
