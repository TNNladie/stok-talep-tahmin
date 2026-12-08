"""Ampirik sızıntı testi: kesim SONRASI veri bozulunca tahmin değişmemeli; kesim ÖNCESİ bozulunca değişmeli (duyarlılık)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.r3.l2.common import *
M.USE_CACHE = False
daily = load_daily(); rng = np.random.default_rng(0)
L0 = pd.read_parquet(M.LINES_PATH)
out = []
for c in ("2010-11-12", "2011-08-19"):
    cut = pd.Timestamp(c)
    hist = daily[daily.date <= cut]
    fut = daily[(daily.date > cut) & (daily.date <= cut + pd.Timedelta(days=28))]
    df_ok = pd.concat([hist, fut.assign(qty=np.nan, price=np.nan)], ignore_index=True)
    # (a) df'de kesim sonrası qty/price çöp
    df_bad = df_ok.copy(); m = df_bad.date > cut
    df_bad.loc[m, "qty"] = rng.uniform(0, 5000, m.sum()); df_bad.loc[m, "price"] = rng.uniform(1, 99, m.sum())
    # (b) lines'ta kesim sonrası kalemler: x7, gürültü + uydurma büyük kalemler
    Lb = L0.copy(); post = Lb.date > cut
    Lb.loc[post, "qty"] = Lb.loc[post, "qty"] * 7 + rng.integers(0, 900, post.sum())
    extra = Lb[post].head(500).copy(); extra["qty"] = 5000.0
    Lb = pd.concat([Lb, extra], ignore_index=True)
    # (c) kontrol: kesimden ÖNCE (son 20 gün) kalemler bozulur
    df_c = df_ok.copy(); pre = (df_c.date > cut - pd.Timedelta(days=20)) & (df_c.date <= cut)
    df_c.loc[pre, "qty"] = df_c.loc[pre, "qty"] * 1.5
    res = {}
    for name, df_, L_ in (("temiz", df_ok, L0), ("df_sonrasi_bozuk", df_bad, L0), ("lines_sonrasi_bozuk", df_ok, Lb),
                          ("ikisi_bozuk", df_bad, Lb), ("KONTROL_oncesi_bozuk", df_c, L0)):
        M._LINES_OVERRIDE = L_
        res[name] = {"total": M.predict(df_, cut, 28), "base": M.predict_base(df_, cut, 28), "bulk": M.predict_bulk(df_, cut, 28)}
    M._LINES_OVERRIDE = None
    for name in ("df_sonrasi_bozuk", "lines_sonrasi_bozuk", "ikisi_bozuk", "KONTROL_oncesi_bozuk"):
        d = {k: float(np.abs(res["temiz"][k]["pred"].to_numpy() - res[name][k].sort_values(["item_id", "date"]).reset_index(drop=True)["pred"].to_numpy()).max()
                      if False else np.abs(res["temiz"][k].sort_values(["item_id", "date"])["pred"].to_numpy() - res[name][k].sort_values(["item_id", "date"])["pred"].to_numpy()).max()) for k in ("total", "base", "bulk")}
        line_ = f"kesim {c} | {name:<22} max|fark| total={d['total']:.3g} base={d['base']:.3g} bulk={d['bulk']:.3g}"
        print(line_); out.append(line_)
        if name != "KONTROL_oncesi_bozuk": assert max(d.values()) == 0.0, line_
        else: assert max(d.values()) > 0.0, "kontrol duyarsız"
    # lines süzgeç assert'i
    M._LINES_OVERRIDE = Lb
    assert M.lines_upto(cut)["date"].max() <= cut; M._LINES_OVERRIDE = None
Path(__file__).with_name("leak_test.log").write_text("\n".join(out) + "\nSONUC: GECTI (kesim sonrasi bozma -> fark 0; kesim oncesi bozma -> fark > 0)\n")
print("GECTI")
