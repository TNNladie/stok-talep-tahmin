"""Stok çıktısı: "baz talep + toptan sipariş" ayrıştırmalı 28 günlük TOPLAM talep modeli (`stock`, Tur 3 / L2).

Neden? Günlük modeller (MAE odaklı) toptan siparişlerin öngörülemezliği yüzünden toplam talebi düşük tahmin eder
(Bias ~0,4-0,7). Stok kararı toplam talebe bağlıdır; bu yüzden talep iki parçaya ayrılır:

    toplam = baz + λ × toptan

* Baz talep: fatura kalemi < `bulk_threshold` (200) adet olan satışlar. Düzenlileştirilmiş, Poisson kayıplı,
  kırpmasız LightGBM (3 tohum, yarı ömrü 90 gün olan zaman ağırlığı, mağaza sezon öznitelikleri) ile son 28 açık
  günün baz ortalamasının yarı yarıya harmanı; kapalı günlerde 0.
* Toptan: kalem >= 200 adet. Ürün başına son 60 AÇIK günün toptan hacmi / 60, mağaza ortalamasına %30 büzülmüş,
  × is_open ("beklenen toptan"; zamanı rastgele olduğu için ürün-gün düzeyinde tahmin edilmez).
* λ = 1,25: Tur 3'te 6 dev katında (Q4 2010 + yaz 2011) seçildi (experiments/r3/l2, experiments/r3/combo).

* Tatil düzeltmesi (`stock.holiday`, Tur 3 not (e)): ay-gün penceresinde (1 Aralık - 15 Ocak) baz ve toptan, geçen yılın aynı
  dönemindeki açık gün başı satışın kesim öncesi düzeye oranıyla çarpılır (`holiday_factors`); yalnızca kesim öncesi veriden
  öğrenilir, pencere dışında f = 1.

Bu modül harness'e, önbelleğe ve dosya yazımına bağlı DEĞİLDİR; yalnızca (a) günlük tablo (`df`) ve (b) kalem
tablosu (`lines`, `src.data.clean.build_lines`) ile çalışır. Parametreler `configs/config.yaml` `stock:` bölümündedir.

Sızıntı güvenceleri (tests/test_core.py::test_stock_no_leakage):
  1. `df`'de kesimden sonraki qty ve price her çağrıda NaN yapılır; yalnızca takvim (is_open) gelecekte bilinir.
  2. `lines` her çağrıda `date <= kesim` ile süzülür ve assert edilir; kesim sonrası kalemler hiç okunmaz.
  3. Toptan eşiği sabittir (200) ve baz/toptan ayrımı yalnızca kesim öncesi kalemlerle yapılır; beklenen toptan
     yalnızca kesim öncesi açık günlerden hesaplanır.
  4. Mağaza sezon öznitelikleri t-28 (geçen yıl için t-350) ve daha eski veriyi kullanır; sezon indeksi yalnızca
     kesim öncesi (maskelenmiş) tablodan hesaplanır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build import add_features, feature_columns
from src.models.ml import SeedBag, time_weights

# Bu sütunlar yalnızca `stock` modelinin içindir; feature_columns hepsini otomatik alır.
_STORE_FEATS = ("st_l28", "st_l91", "st_sea14", "st_sea28", "st_yoy", "st_exp", "item_share91", "item_share28", "item_exp")


# ------------------------------------------------------------------ veri hazırlığı
def _prepare(df: pd.DataFrame, lines: pd.DataFrame, cut, horizon: int, threshold: float):
    """Maskeli günlük tablo + baz seri + kesim öncesi toptan (item_id, date) tablosu.

    df: item_id, date, qty, price, is_open (gelecek satırlarında qty NaN olabilir).
    Döner: (d: maskeli df (kesim+ufuk'a kadar), x: d ile aynı ama qty = baz qty (kesim sonrası NaN), bulk: Series)."""
    cut = pd.Timestamp(cut)
    end = cut + pd.Timedelta(days=horizon)
    d = df.loc[df["date"] <= end, ["item_id", "date", "qty", "price", "is_open"]].copy()
    d["item_id"] = d["item_id"].astype(str)
    post = d["date"] > cut
    d.loc[post, ["qty", "price"]] = np.nan                       # (1) kesim sonrası qty/price görülmez

    L = lines[lines["date"] <= cut]                              # (2) kesim sonrası kalemler hiç okunmaz
    assert len(L) == 0 or L["date"].max() <= cut, "kesim sonrası kalem sızdı"
    L = L.assign(item_id=L["item_id"].astype(str))
    bulk = L["qty"].where(L["qty"] >= threshold, 0.0).groupby([L["item_id"], L["date"]]).sum()   # (3) eşik sabit

    bk = bulk.rename("bulk").reset_index()
    x = d.merge(bk, on=["item_id", "date"], how="left")
    b = x.pop("bulk").fillna(0.0)
    hist = x["date"] <= cut
    x["qty"] = np.where(hist, x["qty"] - b, np.nan)
    assert (x.loc[hist, "qty"] >= -1e-6).all(), "negatif baz talep: kalem tablosu günlük tabloyla tutarsız"
    x["qty"] = x["qty"].clip(lower=0)
    return d, x, bulk


# ------------------------------------------------------------------ mağaza sezon öznitelikleri
def _to_long(df: pd.DataFrame, wide: pd.DataFrame) -> np.ndarray:
    s = wide.unstack()
    idx = pd.MultiIndex.from_arrays([df["item_id"].to_numpy(), df["date"].to_numpy()])
    return s.reindex(idx).to_numpy()


def store_features(feat: pd.DataFrame) -> pd.DataFrame:
    """Mağaza baz seviyesi (28/91 gün), geçen yıl mağaza baz sezon indeksi (14/28 gün), mağaza YoY büyüme,
    beklenen mağaza/ürün seviyesi ve ürünün mağaza içi payı. Hepsi shift >= 28 (geçen yıl: >= 350)."""
    feat = feat.copy()
    q = feat.pivot(index="date", columns="item_id", values="qty").sort_index()
    q = q.reindex(pd.date_range(q.index.min(), q.index.max(), freq="D"))
    S = q.sum(axis=1, min_count=1)
    s28 = S.shift(28)
    st_l28 = s28.rolling(28, min_periods=14).mean()
    st_l91 = s28.rolling(91, min_periods=45).mean()
    ly14 = S.shift(357).rolling(14, min_periods=10).mean()            # t-370..t-357
    ly28 = S.shift(350).rolling(28, min_periods=20).mean()            # t-377..t-350
    lyb = S.shift(392).rolling(91, min_periods=60).mean()             # t-482..t-392 (cari 91 gün düzeyinin geçen yılı)
    sea14 = ly14 / lyb.where(lyb > 0)
    sea28 = ly28 / lyb.where(lyb > 0)
    yoy = st_l91 / lyb.where(lyb > 0)
    st_exp = st_l91 * sea28
    qs = q.shift(28)
    sh91 = qs.rolling(91, min_periods=45).sum().div(s28.rolling(91, min_periods=45).sum().where(lambda v: v > 0), axis=0)
    sh28 = qs.rolling(28, min_periods=14).sum().div(s28.rolling(28, min_periods=14).sum().where(lambda v: v > 0), axis=0)
    new = {}
    for name, ser in (("st_l28", st_l28), ("st_l91", st_l91), ("st_sea14", sea14), ("st_sea28", sea28),
                      ("st_yoy", yoy), ("st_exp", st_exp)):
        new[name] = ser.reindex(feat["date"]).to_numpy()
    new["item_share91"] = _to_long(feat, sh91)
    new["item_share28"] = _to_long(feat, sh28)
    new["item_exp"] = new["st_exp"] * new["item_share91"]
    for k, v in new.items():
        feat[k] = v
    return feat


# ------------------------------------------------------------------ BAZ
def _lgb_params(cfg: dict) -> dict:
    """models.lightgbm (tuned dahil) üzerine stock.lightgbm geçersiz kılmaları; hedef Poisson."""
    p = dict(cfg["models"]["lightgbm"])
    p.pop("tweedie_variance_power", None)
    p["objective"] = "poisson"
    p["n_jobs"] = int(cfg["stock"].get("n_jobs", 1))
    p.update(cfg["stock"]["lightgbm"])
    return p


def _base_lightgbm(x: pd.DataFrame, cut: pd.Timestamp, horizon: int, cfg: dict) -> pd.DataFrame:
    from src.evaluation.backtest import train_matrix  # döngüsel içe aktarmayı önlemek için yerel

    sc, fc = cfg["stock"], cfg["forecast"]
    feat = store_features(add_features(x, fc["lags"], fc["rolling_windows"], fc["horizon"]))
    cols = feature_columns(feat)
    train = train_matrix(feat, cut)
    assert train["date"].max() <= cut, "eğitim kesimi aştı"
    test = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=horizon))]
    m = SeedBag("lightgbm", _lgb_params(cfg), sc["seeds"])
    m.fit(train[cols], train["qty"], sample_weight=time_weights(train["date"], sc["half_life_days"]))
    pred = np.clip(m.predict(test[cols]), 0, None) * test["is_open"].to_numpy()
    return pd.DataFrame({"item_id": test["item_id"].values, "date": test["date"].values, "pred": pred})


def predict_base(df: pd.DataFrame, lines: pd.DataFrame, cut, horizon: int, cfg: dict) -> pd.DataFrame:
    """Baz talep tahmini: (1-β)·LightGBM + β·son `ma_window` açık günün baz ortalaması, × is_open."""
    cut, sc = pd.Timestamp(cut), cfg["stock"]
    d, x, _ = _prepare(df, lines, cut, horizon, sc["bulk_threshold"])
    b = _base_lightgbm(x, cut, horizon, cfg)
    beta = sc["ma_beta"]
    if beta:
        h = x[(x["date"] <= cut) & (x["is_open"] == 1)].sort_values("date")
        lvl = h.groupby("item_id")["qty"].apply(lambda s: s.tail(int(sc["ma_window"])).mean())
        fo = d[(d["date"] > cut)][["item_id", "date", "is_open"]]
        b = b.merge(fo, on=["item_id", "date"])
        b["pred"] = ((1 - beta) * b["pred"] + beta * b["item_id"].map(lvl).fillna(0.0)) * b["is_open"]
        b = b[["item_id", "date", "pred"]]
    return b


# ------------------------------------------------------------------ TOPTAN
def predict_bulk(df: pd.DataFrame, lines: pd.DataFrame, cut, horizon: int, cfg: dict) -> pd.DataFrame:
    """Beklenen günlük toptan hacmi (λ uygulanmamış): ürün başına son `bulk_window` AÇIK günün toptan hacmi / pencere
    uzunluğu, mağaza ortalamasına `bulk_shrink` kadar büzülmüş, × is_open. Yalnızca kesim öncesi veri."""
    cut, sc = pd.Timestamp(cut), cfg["stock"]
    d, _, bulk = _prepare(df, lines, cut, horizon, sc["bulk_threshold"])
    op = d.groupby("date")["is_open"].max()
    hist_open = op[(op.index <= cut) & (op > 0)]
    days = hist_open.index[-int(sc["bulk_window"]):]
    items = sorted(d["item_id"].unique())
    bw = bulk.unstack(0).reindex(index=days, columns=items).fillna(0.0)
    per_day = bw.sum(axis=0) / len(days)                       # ürün başına açık gün başına toptan
    s = sc["bulk_shrink"]
    est = (1 - s) * per_day + s * per_day.mean()
    fut = d[d["date"] > cut][["item_id", "date", "is_open"]].copy()
    fut["pred"] = fut["item_id"].map(est).fillna(0.0).to_numpy() * fut["is_open"].to_numpy()
    return fut[["item_id", "date", "pred"]].reset_index(drop=True)


# ------------------------------------------------------------------ TATİL (Noel/yılbaşı) takvim faktörü
def _md(dates) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    return (d.month * 100 + d.day).to_numpy()


def _in_window(dates, start: str, end: str) -> np.ndarray:
    """Takvimde (ay-gün) [start, end] aralığı; aralık yılı aşabilir (ör. 12-01 → 01-15)."""
    sm, sd = map(int, start.split("-"))
    em, ed = map(int, end.split("-"))
    a, b, md = sm * 100 + sd, em * 100 + ed, _md(dates)
    return (md >= a) & (md <= b) if a <= b else (md >= a) | (md <= b)


def _shift_year(ts: pd.Timestamp, k: int) -> pd.Timestamp:
    try:
        return ts.replace(year=ts.year - k)
    except ValueError:                                   # 29 Şubat
        return (ts - pd.Timedelta(days=1)).replace(year=ts.year - k)


def holiday_factors(daily: pd.DataFrame, cut, future_dates, cfg: dict, level_days: int) -> dict:
    """Tatil penceresi takvim faktörü f(d), YALNIZCA kesim öncesi veriden (`daily`: date, qty, is_open; mağaza günlük serisi).

    Her geçmiş yıl k = 1, 2, ... için: kesimin k yıl öncesi (aynı ay-gün) `cut_k`; referans düzey R_k = cut_k'ya kadarki son
    `level_days` AÇIK günün ortalaması (modelin kullandığı düzeyin geçen yıldaki karşılığı; en az `min_ref_open` açık gün gerekir,
    yoksa o yıl atlanır). Gelecek gün d için geçen yılın aynı ay-gün civarındaki (±`half_width` gün)
    açık günlerin ortalaması P_k(d);
    faktör f_k(d) = P_k(d) / R_k. Birden çok yıl varsa yıllar üzerinde ortalanır; veri yoksa f = 1.
    f yalnızca ay-gün pencere [start, end] içinde uygulanır, dışında 1'dir; `shrink` ile 1'e çekilir, [lo, hi]'ye kırpılır.
    Döner: {date: f}."""
    hc, cut = cfg["stock"]["holiday"], pd.Timestamp(cut)
    s = daily[daily["date"] <= cut].set_index("date")
    assert len(s) == 0 or s.index.max() <= cut, "kesim sonrası veri sızdı"
    q, op = s["qty"], s["is_open"] > 0
    fut = pd.DatetimeIndex(future_dates)
    win = _in_window(fut, hc["start"], hc["end"])
    out = {}
    for i, d in enumerate(fut):
        if not win[i]:
            out[d] = 1.0
            continue
        fs = []
        for k in range(1, int(hc["max_years"]) + 1):
            ck = _shift_year(cut, k)
            ref = q[(q.index <= ck) & op.reindex(q.index).fillna(False).to_numpy()].tail(level_days)
            if len(ref) < int(hc["min_ref_open"]) or ref.mean() <= 0:
                continue
            dk = _shift_year(d, k)
            hw = pd.Timedelta(days=int(hc["half_width"]))
            near = q[(q.index >= dk - hw) & (q.index <= dk + hw) & (q.index <= cut) & op.to_numpy()]
            if len(near) == 0:
                continue
            fs.append(near.mean() / ref.mean())
        f = float(np.mean(fs)) if fs else 1.0
        f = 1.0 + float(hc["shrink"]) * (f - 1.0)
        out[d] = float(np.clip(f, hc["lo"], hc["hi"]))
    return out


# ------------------------------------------------------------------ birleşik
def predict_stock(df: pd.DataFrame, lines: pd.DataFrame, cut, horizon: int, cfg: dict) -> pd.DataFrame:
    """Stok çıktısı: baz + λ × beklenen toptan. Döner: DataFrame[item_id, date, pred] (>= 0, kapalı gün = 0).

    df: günlük tablo (item_id, date, qty, price, is_open); kesim sonrası satırlarda yalnızca takvim (is_open) bilinir —
    qty değerleri verilse de kullanılmaz. lines: kalem tablosu (clean.build_lines); kesim sonrası kalemler okunmaz."""
    cut = pd.Timestamp(cut)
    b = predict_base(df, lines, cut, horizon, cfg)
    bu = predict_bulk(df, lines, cut, horizon, cfg)
    m = b.merge(bu.rename(columns={"pred": "bulk"}), on=["item_id", "date"], how="inner")
    assert len(m) == len(b) == len(bu), "baz ve toptan tahminleri hizalanmadı"
    hc = cfg["stock"].get("holiday") or {}
    if hc.get("enabled", False):
        fb, fu = holiday_factors_for_cut(df, lines, cut, horizon, cfg, m["date"].unique())
        m["pred"] = m["pred"] * m["date"].map(fb).to_numpy()
        m["bulk"] = m["bulk"] * m["date"].map(fu).to_numpy()
    m["pred"] = (m["pred"] + cfg["stock"]["lam"] * m["bulk"]).clip(lower=0)
    return m[["item_id", "date", "pred"]].reset_index(drop=True)


def holiday_factors_for_cut(df: pd.DataFrame, lines: pd.DataFrame, cut, horizon: int, cfg: dict, future_dates):
    """Baz ve toptan için tatil faktörleri ({date: f}); mağaza günlük serileri yalnızca kesim öncesi veriden kurulur."""
    sc = cfg["stock"]
    d, x, bulk = _prepare(df, lines, cut, horizon, sc["bulk_threshold"])
    cut = pd.Timestamp(cut)
    base_d = x[x["date"] <= cut].groupby("date").agg(qty=("qty", "sum"), is_open=("is_open", "max")).reset_index()
    bulk_d = base_d[["date", "is_open"]].copy()
    bulk_d["qty"] = bulk.groupby(level=1).sum().reindex(bulk_d["date"]).fillna(0.0).to_numpy()
    fb = holiday_factors(base_d, cut, future_dates, cfg, int(sc["ma_window"]))
    fu = holiday_factors(bulk_d, cut, future_dates, cfg, int(sc["bulk_window"]))
    return fb, fu
