"""Deney 1 tablosu: önbellekten günlük modeller × medyan ağırlığı; 28g toplam kalite."""
import sys, json
from lib import *
from lib import _key
split = sys.argv[1]
daily = load_daily()
names = sys.argv[2:] or ["tw12_c99","tw135_c99","tw15_c99","poi_c99","tw135_cNone","tw135_c995","final_bag"]
res = []
for n in names:
    for w in (0.0, 0.2, 0.4):
        def fn(df, cut, h, n=n, w=w):
            b = pd.read_parquet(_key(n, cut))
            return blend_median(b, df, cut, w) if w else b
        r = evaluate(daily, fn, split, f"{n}|w={w}")
        print(show(r), flush=True)
        res.append({k: v for k, v in r.items() if k != "_preds"})
pd.DataFrame(res).to_csv(Path(__file__).parent / f"grid_{split}.csv", index=False)
