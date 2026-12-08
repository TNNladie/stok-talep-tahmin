"""Deney 2/3: iki çıktılı yaklaşım (T̂ seviyesi × final şekli) ve k kalibrasyonu; LOFO ile k seçimi."""
import sys, itertools
from lib import *
from lib import _key

split = sys.argv[1] if len(sys.argv) > 1 else "val"
daily = load_daily()
cuts = cutoffs(daily, split)


def load_fold(cut):
    df = mask_future(daily, cut)
    fin = blend_median(pd.read_parquet(_key("final_bag", cut)), df, cut, 0.4)
    cal = calendar(df, cut)
    act = daily[(daily.date > cut) & (daily.date <= cut + pd.Timedelta(days=H))][["item_id", "date", "qty"]]
    m = act.merge(fin.rename(columns={"pred": "final"}), on=["item_id", "date"]).merge(cal, on=["item_id", "date"])
    T = {}
    for n in ("poi_c99", "poi_cNone", "tw135_c99", "tw15_c99"):
        if _key(n, cut).exists():
            p = pd.read_parquet(_key(n, cut))
            T[n] = p.groupby("item_id").pred.sum()
    t = pd.read_parquet(CACHE / f"tot_{cut.date()}.parquet").set_index("item_id")
    T["tot_tw"] = t["tot_tw"]; T["ma28"] = t["ma28"]
    return m, pd.DataFrame(T)


folds = [load_fold(c) for c in cuts]


def allot(m, That, beta=1.0):
    """günlük = final × (T̂/Σfinal)^beta ; beta=1: tam dağıtım. Σfinal=0 ise açık günlere eşit."""
    fs = m.groupby("item_id").final.transform("sum")
    nopen = m.groupby("item_id").is_open.transform("sum").clip(lower=1)
    Th = m["item_id"].map(That)
    shape = np.where(fs > 0, m["final"] / fs.replace(0, np.nan), m["is_open"] / nopen)
    full = Th * shape
    if beta == 1.0:
        return full.to_numpy()
    ratio = (Th / fs.replace(0, np.nan)).fillna(1.0)
    return (m["final"] * ratio ** beta).to_numpy()


def fold_metrics(m, pred):
    mae = np.abs(m.qty - pred).mean()
    g = pd.DataFrame({"q": m.qty, "p": pred, "i": m.item_id}).groupby("i").sum()
    return mae, (g.q - g.p).abs().sum() / g.q.sum() * 100, g.p.sum() / g.q.sum()


def build(src, k, beta=1.0):
    """src: callable(fold_index_df)-> Series T̂ ; k çarpan."""
    out = []
    for m, T in folds:
        if src == "final":
            pred = m["final"].to_numpy() * k
        else:
            That = src(T) * k
            pred = allot(m, That, beta)
        out.append(fold_metrics(m, pred))
    return np.array(out)  # (fold,3)


SRC = {
    "final": "final",
    "poi": lambda T: T["poi_c99"],
    "ma28": lambda T: T["ma28"],
    "tot_tw": lambda T: T["tot_tw"],
    "avg3": lambda T: (T["poi_c99"] + T["ma28"] + T["tot_tw"]) / 3,
    "poi+ma": lambda T: (T["poi_c99"] + T["ma28"]) / 2,
}
if "poi_cNone" in folds[0][1]:
    SRC["poiN"] = lambda T: T["poi_cNone"]
    SRC["poiN+ma"] = lambda T: (T["poi_cNone"] + T["ma28"]) / 2
    SRC["avg3N"] = lambda T: (T["poi_cNone"] + T["ma28"] + T["tot_tw"]) / 3
KS = np.round(np.arange(0.6, 1.5001, 0.05), 3)
BETAS = [1.0, 0.75, 0.5]
rows = []
for sname, src in SRC.items():
    for beta in (BETAS if sname != "final" else [1.0]):
        R = {k: build(src, k, beta) for k in KS}
        for crit in ("WAPE28", "MAE"):
            ci = 1 if crit == "WAPE28" else 0
            # LOFO: 2 katta k seç, 3.de ölç
            held = []
            for f in range(len(folds)):
                tr = [i for i in range(len(folds)) if i != f]
                kbest = min(KS, key=lambda k: R[k][tr, ci].mean())
                held.append(R[kbest][f])
            held = np.array(held).mean(axis=0)
            kall = min(KS, key=lambda k: R[k][:, ci].mean())
            a = R[kall].mean(axis=0)
            rows.append(dict(src=sname, beta=beta, crit=crit, k_all=kall, MAE_lofo=held[0], W28_lofo=held[1], Bias_lofo=held[2],
                             MAE_in=a[0], W28_in=a[1], Bias_in=a[2]))
r = pd.DataFrame(rows).round(3)
r.to_csv(Path(__file__).parent / f"combo_{split}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(r.to_string())
