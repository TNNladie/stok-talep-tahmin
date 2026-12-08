import sys; sys.path.insert(0, "/home/claude/stok-talep-tahmin")
import numpy as np, pandas as pd
from experiments.harness import load_daily, cutoffs
from experiments.r2_a2.model import new_features, line_series
d = load_daily(); dates = pd.date_range(d.date.min(), d.date.max(), freq="D")
ok = True
for split in ("val", "test"):
    for cut in cutoffs(d, split):
        a = new_features(cut, dates)                          # kesim sonrası kalem YOK (NaN)
        b = new_features(cut, dates, data_until=cut + pd.Timedelta(days=28))   # kesim+28'e kadar veri VAR
        m = a.merge(b, on=["date", "item_id"], suffixes=("_a", "_b"))
        w = m[(m.date <= cut + pd.Timedelta(days=28))]
        cols = [c for c in a.columns if c.startswith("nf_")]
        diff = max(np.nanmax(np.abs(w[c + "_a"].fillna(-1e9) - w[c + "_b"].fillna(-1e9))) for c in cols)
        # NaN desenleri de aynı mı
        nan_same = all((w[c + "_a"].isna() == w[c + "_b"].isna()).all() for c in cols)
        # kontrol: kesim+29..'da (shift ihlali beklenen) farkın OLMASI testin duyarlı olduğunu gösterir
        late = m[(m.date > cut + pd.Timedelta(days=28)) & (m.date <= cut + pd.Timedelta(days=40))]
        late_diff = max((np.nanmax(np.abs(late[c + "_a"].fillna(-1e9) - late[c + "_b"].fillna(-1e9))) for c in cols if len(late)), default=None)
        print(split, cut.date(), "kesim..+28 max|fark|=", diff, "NaN aynı:", nan_same, "| (+29..+40 duyarlılık kontrolü) =", "fark VAR" if late_diff else "(veri yok)")
        ok &= diff == 0 and nan_same
print("SIZINTI TESTI:", "GECTI" if ok else "KALDI")
