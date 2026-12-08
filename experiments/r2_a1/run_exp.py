import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.harness import load_daily, evaluate, show
from experiments.r2_a1 import model as M

d = load_daily()
VARS = {
 "K1  (28)":              dict(shifts=(28,)),
 "B2  (14,28)":           dict(shifts=(14, 28)),
 "B4  (7,14,21,28)":      dict(shifts=(7, 14, 21, 28)),
 "B7  (4,8,..,28)":       dict(shifts=(4, 8, 12, 16, 20, 24, 28)),
}
which = sys.argv[1:] or list(VARS)
out = Path(__file__).parent / "exp_log.jsonl"
for name in which:
    kw = dict(seeds=(42,)); kw.update(eval(name) if name.startswith("{") else VARS[name])
    cache = {}
    def raw_fn(df, cut, h, kw=kw, cache=cache):
        r = M.raw_predict(df, cut, h, **kw); cache[cut] = r; return r
    def blend_fn(df, cut, h, cache=cache):
        return M.blend(df, cut, cache[cut])
    for tag, fn in (("raw", raw_fn), ("blend0.6/0.4", blend_fn)):
        r = evaluate(d, fn, "val", f"{name} {tag}")
        print(show(r), flush=True)
        r.pop("_preds")
        with open(out, "a") as f: f.write(json.dumps(r) + "\n")
