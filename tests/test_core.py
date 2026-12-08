import numpy as np
import pandas as pd

from src.config import load_config
from src.data.clean import (
    build_lines,
    clean_online_retail,
    clean_with_lines,
    ensure_is_open,
    fill_missing_days,
    make_demo_data,
    make_demo_lines,
)
from src.evaluation.backtest import backtest, clip_target
from src.evaluation.metrics import mae, mape, wape, wape_total, wape_week_store
from src.evaluation.segments import classify
from src.features.build import add_features, feature_columns, future_open_days, make_future_frame
from src.inventory.policy import recommend
from src.inventory.simulate import simulate
from src.models.baselines import moving_average, seasonal_naive
from src.models.ml import make_model


def test_metrics():
    assert mae([1, 2, 3], [1, 2, 4]) == 1 / 3
    assert np.isclose(mape([0, 10], [5, 5]), 50.0)   # y=0 günü dışarıda
    assert np.isclose(wape([10, 10], [5, 15]), 50.0)


def test_baselines():
    h = np.array([1, 2, 3, 4, 5, 6, 7, 8.0])
    assert seasonal_naive(h, 3).tolist() == [2, 3, 4]
    assert moving_average(h, 2, window=2).tolist() == [7.5, 7.5]


def test_clean_drops_returns_and_fills_days():
    raw = pd.DataFrame({
        "Invoice": ["0", "1", "C2", "3"], "StockCode": ["A", "A", "A", "A"],
        "Quantity": [3, 5, -5, 2],
        "InvoiceDate": ["2010-01-01 08:00", "2010-01-01 10:00", "2010-01-01 11:00", "2010-01-03 09:00"],
        "Price": [1.0, 1.0, 1.0, 1.0], "Country": ["United Kingdom"] * 4,
    })
    out = clean_online_retail(raw)
    # 5 adetlik satış ve iptali birlikte silinir, 3 kalır; 2 Ocak boş gün 0 ile dolar
    assert out["qty"].tolist() == [3, 0, 2]
    assert out["is_open"].tolist() == [1, 0, 1]          # 2 Ocak'ta hiç fatura yok -> kapalı


def test_policy_orders_when_low():
    r = recommend(np.full(28, 10.0), residual_std=3, on_hand=20, lead_time=7, review_period=7)
    assert r.should_order and r.order_qty > 0
    r2 = recommend(np.full(28, 10.0), residual_std=3, on_hand=500)
    assert not r2.should_order


def test_simulation_runs():
    res = simulate(np.full(60, 5.0), lambda t, pos: 50 if pos < 40 else 0, start_stock=40)
    assert set(res) == {"stockout_days", "lost_units", "avg_stock"}


def test_backtest_end_to_end():
    cfg = load_config(tuned=False)
    cfg["forecast"]["n_folds"] = 1
    cfg["models"]["random_forest"]["n_estimators"] = 20
    cfg["models"]["xgboost"]["n_estimators"] = 30
    cfg["models"]["lightgbm"]["n_estimators"] = 30
    _, summary = backtest(make_demo_data(n_items=3, days=300), cfg)
    assert {"persistence", "lightgbm", "xgboost", "random_forest"} <= set(summary.index)


def test_cancel_matched_across_days_by_customer():
    raw = pd.DataFrame({
        "Invoice": ["1", "2", "C3"], "StockCode": ["A", "A", "A"], "Quantity": [5, 5, -5],
        "InvoiceDate": ["2010-01-01 10:00", "2010-01-02 10:00", "2010-01-12 09:00"],
        "Price": [1.0] * 3, "Customer ID": [100.0, 200.0, 200.0], "Country": ["United Kingdom"] * 3,
    })
    out = clean_online_retail(raw).set_index("date")["qty"]
    # İptal 10 gün sonra geldi; aynı müşterinin (200) satışı silinir, 100'ünki kalır
    assert out.loc["2010-01-01"] == 5 and out.sum() == 5


def test_future_frame_has_price_and_closed_days():
    df = make_demo_data(n_items=2, days=200)
    df.loc[df["date"].dt.dayofweek == 5, ["qty", "is_open"]] = 0      # cumartesileri kapat
    full = make_future_frame(df, 28)
    feat = add_features(full, horizon=28)
    fut = feat[feat["date"] > df["date"].max()]
    assert len(fut) == 2 * 28
    assert fut["price_rel"].notna().all()                              # eski hata: NaN -> 0
    assert (fut.loc[fut["dow"] == 5, "is_open"] == 0).all() and (fut.loc[fut["dow"] != 5, "is_open"] == 1).all()


def test_tweedie_for_both_boosters_and_clip():
    assert make_model("xgboost", {}).get_params()["objective"] == "reg:tweedie"
    assert make_model("lightgbm", {}).get_params()["objective"] == "tweedie"
    tr = pd.DataFrame({"item_id": ["a"] * 100, "qty": list(range(99)) + [10_000]})
    assert clip_target(tr, 0.99).max() < 10_000 and clip_target(tr, None).max() == 10_000


def test_segments():
    seg = classify(make_demo_data(n_items=3, days=200)).set_index("item_id")["segment"]
    assert seg["P000"] in {"intermittent", "lumpy"} and seg["P001"] in {"smooth", "erratic"}


def test_bias_metric():
    from src.evaluation.metrics import bias
    assert np.isclose(bias([10, 10], [5, 5]), 0.5)


def test_extra_features_use_only_past():
    """Ek öznitelikler t günü için en fazla t-28'i görür: kesimden sonraki qty'yi silmek
    kesim+28'e kadarki öznitelikleri değiştirmemeli."""
    df = make_demo_data(n_items=2, days=500)
    cut = df["date"].max() - pd.Timedelta(days=60)
    a = add_features(df, horizon=28)
    rng = np.random.default_rng(0)
    df["price"] = df["price"] * rng.uniform(0.8, 1.2, len(df))           # fiyat zamanla değişsin
    a = add_features(df, horizon=28)
    masked = df.copy()
    masked.loc[masked["date"] > cut, ["qty", "price"]] = np.nan
    b = add_features(masked, horizon=28)
    win = (a["date"] > cut) & (a["date"] <= cut + pd.Timedelta(days=28))
    cols = feature_columns(a)
    assert "price_rel" in cols
    pd.testing.assert_frame_equal(a.loc[win, cols].reset_index(drop=True), b.loc[win, cols].reset_index(drop=True))


def test_ensemble_backtest_runs():
    cfg = load_config(tuned=False)
    cfg["forecast"]["n_folds"] = 1
    cfg["models"]["lightgbm"]["n_estimators"] = 20
    cfg["ensemble"]["seeds"] = [1, 2]
    preds, summary = backtest(make_demo_data(n_items=3, days=300), cfg, ["lightgbm", "ensemble"])
    assert {"ensemble", "mm_28_open"} <= set(summary.index)
    assert (preds["pred"] >= 0).all()


def _fast_total_cfg(**kw):
    cfg = load_config(tuned=False)
    cfg["forecast"]["n_folds"] = 1
    cfg["models"]["lightgbm"]["n_estimators"] = 20
    cfg["ensemble"]["seeds"] = [1]
    cfg["total"]["total_model"]["params"]["n_estimators"] = 20
    return cfg


def test_wape_total_unit():
    df = pd.DataFrame({"item_id": ["a", "a", "b", "b"], "y": [5.0, 5.0, 2.0, 2.0], "pred": [8.0, 4.0, 1.0, 1.0]})
    # a: |10-12|=2, b: |4-2|=2 -> 4/14*100; gün içi hatalar birbirini götürür (günlük WAPE farklıdır)
    assert np.isclose(wape_total(df), 4 / 14 * 100)
    assert wape_total(df) != wape(df["y"], df["pred"])


def test_total_model_no_leakage():
    """Kesimden sonraki qty NaN yapılınca toplam çıktı değişmemeli; eğitim kesimleri c'+28 <= kesim."""
    from src.models.total import build_samples, predict_total
    cfg = _fast_total_cfg()
    df = make_demo_data(n_items=3, days=300)
    cut = df["date"].max() - pd.Timedelta(days=28)
    full = make_future_frame(df[df["date"] <= cut], 28)
    fin = full[full["date"] > cut][["item_id", "date"]].assign(pred=3.0)
    a = predict_total(df, cut, 28, fin, cfg)                           # gerçek geleceği içeren tablo
    masked = df.copy()
    masked.loc[masked["date"] > cut, ["qty", "price"]] = np.nan
    b = predict_total(masked, cut, 28, fin, cfg)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    assert (a["pred"] >= 0).all()
    cuts = [cut - pd.Timedelta(days=28 + 7 * k) for k in range(5)]
    S = build_samples(masked, cuts, 28)
    assert (S["cut"] + pd.Timedelta(days=28) <= cut).all() and S["T"].notna().all()


def test_ensemble_total_in_backtest():
    cfg = _fast_total_cfg()
    preds, summary = backtest(make_demo_data(n_items=3, days=300), cfg, ["ensemble", "ensemble_total"])
    assert {"ensemble", "ensemble_total"} <= set(summary.index)
    assert "WAPE_28g" in summary.columns and summary["WAPE_28g"].notna().all()
    assert (preds["pred"] >= 0).all()


def test_policy_prefers_pred_total():
    from src.inventory.policy import demand_column
    assert demand_column(pd.DataFrame({"pred": [1.0]})) == "pred"
    assert demand_column(pd.DataFrame({"pred": [1.0], "pred_total": [2.0]})) == "pred_total"
    # Tur 3: stok çıktısı varsa o; sıralama pred_stock > pred_total > pred
    assert demand_column(pd.DataFrame({"pred": [1.0], "pred_total": [2.0], "pred_stock": [3.0]})) == "pred_stock"
    assert demand_column(pd.DataFrame({"pred": [1.0], "pred_stock": [3.0]})) == "pred_stock"


def test_price_rel_uses_only_past_prices():
    df = make_demo_data(n_items=1, days=200)
    df["price"] = np.where(df["date"] > df["date"].min() + pd.Timedelta(days=150), 100.0, 1.0)
    f = add_features(df, horizon=28)
    early = f[(f["date"] > df["date"].min() + pd.Timedelta(days=40)) & (f["date"] <= df["date"].min() + pd.Timedelta(days=150))]
    assert np.allclose(early["price_rel"], 1.0)                          # sonradan gelen 100'lük fiyat geçmişe sızmaz


def test_total_output_independent_of_unmasked_features():
    """backtest.run_ml total modeline maskesiz feat verir: maskeli feat ile aynı sonucu vermeli (gereksizlik kanıtı)."""
    from src.models.total import fit_total_model, mask_future, predict_total
    cfg = _fast_total_cfg()
    df = make_demo_data(n_items=3, days=300)
    cut = df["date"].max() - pd.Timedelta(days=28)
    fin = df[df["date"] > cut][["item_id", "date"]].assign(pred=3.0)
    f_full = add_features(df, horizon=28)
    f_mask = add_features(mask_future(df, cut), horizon=28)
    a = predict_total(f_full, cut, 28, fin, cfg, model=fit_total_model(f_full, cut, cfg, feat=f_full), feat=f_full)
    b = predict_total(f_mask, cut, 28, fin, cfg, model=fit_total_model(f_mask, cut, cfg, feat=f_mask), feat=f_mask)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_total_model_without_is_open_column():
    """Yüklenen CSV'de is_open yok (date,item_id,qty,price): toplam ve günlük yol çalışmalı."""
    from src.models.train import fit_final, fit_total_final, predict_future
    cfg = _fast_total_cfg()
    df = make_demo_data(n_items=3, days=300).drop(columns="is_open")
    assert "is_open" not in df
    m, cols = fit_final(df, cfg, "ensemble")
    tm = fit_total_final(df, cfg)
    fut = predict_future(m, df, cfg, cols, tm)
    assert len(fut) == 3 * 28 and {"pred", "pred_total"} <= set(fut.columns)
    assert fut["pred_total"].notna().all() and (fut["pred_total"] >= 0).all()


def test_ensure_is_open_derivation():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-01"] * 2 + ["2020-01-02"] * 2),
                       "item_id": ["a", "b"] * 2, "qty": [0.0, 2.0, 0.0, 0.0]})
    assert ensure_is_open(df)["is_open"].tolist() == [1, 1, 0, 0]       # 2 Ocak'ta hiçbir üründe satış yok
    df2 = df.assign(is_open=1)
    assert ensure_is_open(df2) is df2                                    # sütun varsa dokunulmaz


def test_ma28_source_counts_open_days():
    from src.models.total import fit_total_model
    cfg = _fast_total_cfg()
    cfg["total"]["sources"] = ["ma28"]
    df = make_demo_data(n_items=2, days=200)
    cut = df["date"].max() - pd.Timedelta(days=28)
    df.loc[df["date"] > cut + pd.Timedelta(days=14), ["is_open"]] = 0    # ufkun son yarısı kapalı
    tm = fit_total_model(df, cut, cfg)
    got = tm.source_totals(df, None, cfg)["ma28"]
    h = df[df["date"] <= cut].sort_values("date")
    last = h[h["date"] > cut - pd.Timedelta(days=28)]
    exp = last.groupby("item_id")["qty"].mean() * 14
    assert np.allclose(got.to_numpy(), exp.reindex(got.index).to_numpy())


def test_future_open_rule_saturday_vs_holiday():
    dates = pd.date_range("2009-12-01", "2011-12-09")
    cal = pd.DataFrame({"date": dates, "item_id": "a"})
    cal["is_open"] = (cal["date"].dt.dayofweek != 5).astype(int)
    cal.loc[(cal["date"].dt.month == 12) & (cal["date"].dt.day.between(25, 27)), "is_open"] = 0   # Noel kapanışı
    cal.loc[cal["date"] == "2010-07-17", "is_open"] = 0
    cal["qty"] = 1.0
    fut = pd.date_range("2011-12-10", "2012-01-06")
    got = pd.Series(future_open_days(cal, fut), index=fut)
    assert got["2011-12-24"] == 0 and got["2011-12-25"] == 0 and got["2011-12-26"] == 0
    assert got["2011-12-28"] == 1
    # 2010-12-25 cumartesiydi (zaten dow ile kapalı) -> 2011-12-25 pazar, tatil kuralı yine kapatır;
    # ama 2010-07-17 cumartesi kapanışı 17 Temmuz'u kapalı yapmamalı:
    assert future_open_days(cal, pd.DatetimeIndex(["2012-07-17"]))[0] == 1


def test_fill_missing_days_no_backfill():
    daily = pd.DataFrame({"date": pd.to_datetime(["2020-01-05", "2020-01-10"]), "item_id": ["a", "a"],
                          "qty": [1.0, 2.0], "price": [3.0, 4.0]})
    out = fill_missing_days(daily).set_index("date")
    assert out.loc["2020-01-01":"2020-01-04", "price"].isna().all()      # ilk satıştan önce gelecek fiyat yazılmaz
    assert out.loc["2020-01-06", "price"] == 3.0                         # ileri taşıma sürer
    f = add_features(out.reset_index(), horizon=28)
    assert np.isfinite(f["price_rel"].fillna(0)).all()


def test_recommendation_python_floats():
    r = recommend(np.full(28, 10.0), residual_std=3, on_hand=20)
    assert all(type(getattr(r, f)) is float for f in ("safety_stock", "reorder_point", "order_qty"))


# ----------------------------------------------------------------------------- Tur 3: stock modeli, kalem tablosu
def _fast_stock_cfg(threshold: float = 12.0):
    """Hızlı stock yapılandırması; demo talebi küçük olduğundan toptan eşiği düşürülür (gerçek veride 200)."""
    cfg = _fast_total_cfg()
    cfg["stock"]["seeds"] = [1]
    cfg["stock"]["lightgbm"]["n_estimators"] = 25
    cfg["stock"]["bulk_threshold"] = threshold
    return cfg


def _demo_with_bulk(n_items=3, days=300):
    """Demo günlük tablo + tutarlı kalem tablosu; birkaç büyük toptan kalem eklenir (günlük toplamlara da yansır)."""
    daily = make_demo_data(n_items=n_items, days=days)
    lines = make_demo_lines(daily)
    rng = np.random.default_rng(3)
    extra = []
    for k in range(25):
        it = f"P{int(rng.integers(0, n_items)):03d}"
        dt = daily["date"].min() + pd.Timedelta(days=int(rng.integers(5, days - 5)))
        q = float(rng.integers(40, 90))
        extra.append({"invoice": f"B{k}", "item_id": it, "customer_id": 1.0, "ts": dt + pd.Timedelta(hours=11),
                      "date": dt, "qty": q, "price": 1.0})
        daily.loc[(daily["item_id"] == it) & (daily["date"] == dt), "qty"] += q
        daily.loc[daily["date"] == dt, "is_open"] = 1
    return daily, pd.concat([lines, pd.DataFrame(extra)], ignore_index=True)


def test_lines_match_daily():
    """Kalem tablosu günlük tabloyla birebir tutarlı: (ürün, gün) kalem toplamı = günlük qty; iptaller düşülmüş."""
    raw = pd.DataFrame({
        "Invoice": ["1", "2", "C3", "4", "5", "6"], "StockCode": ["A", "A", "A", "A", "B", "B"],
        "Quantity": [5, 5, -5, 300, 7, 9],
        "InvoiceDate": ["2010-01-01 10:00", "2010-01-02 10:00", "2010-01-12 09:00", "2010-01-04 08:00",
                        "2010-01-04 09:00", "2010-01-05 09:00"],
        "Price": [1.0] * 6, "Customer ID": [100.0, 200.0, 200.0, 300.0, 400.0, 400.0], "Country": ["United Kingdom"] * 6,
    })
    daily, lines = clean_with_lines(raw)
    assert daily.equals(clean_online_retail(raw)) and lines.equals(build_lines(raw))
    assert {"invoice", "item_id", "customer_id", "ts", "date", "qty", "price"} == set(lines.columns)
    assert (lines["qty"] > 0).all()
    tot = lines.groupby(["item_id", "date"])["qty"].sum()
    m = daily.set_index(["item_id", "date"])["qty"]
    pd.testing.assert_series_equal(tot, m[m > 0], check_names=False, check_freq=False, check_dtype=False)
    assert lines.loc[lines["invoice"] == "2", "qty"].empty          # müşteri 200'ün satışı iptalle silindi
    assert lines["qty"].max() == 300                                  # toptan kalem korunur


def test_stock_no_leakage():
    """Kesimden sonraki qty/price ve kalemler bozulunca stock çıktısı DEĞİŞMEMELİ; kesim öncesi bozulursa değişmeli."""
    from src.models.stock import predict_stock
    cfg = _fast_stock_cfg()
    daily, lines = _demo_with_bulk()
    cut = daily["date"].max() - pd.Timedelta(days=28)
    base = predict_stock(daily, lines, cut, 28, cfg)
    assert (base["pred"] >= 0).all() and len(base) == 3 * 28

    rng = np.random.default_rng(1)
    bad = daily.copy()
    post = bad["date"] > cut
    bad.loc[post, "qty"] = rng.uniform(0, 5000, post.sum())               # gelecek qty çöp
    bad.loc[post, "price"] = rng.uniform(0, 50, post.sum())
    bl = lines.copy()
    pl = bl["date"] > cut
    bl.loc[pl, "qty"] = bl.loc[pl, "qty"] * 7 + 3                          # gelecek kalemler bozuk
    junk = bl[pl].head(5).assign(qty=5000.0, invoice="X")                  # uydurma dev kalemler
    bl = pd.concat([bl, junk], ignore_index=True)
    out = predict_stock(bad, bl, cut, 28, cfg)
    pd.testing.assert_frame_equal(base, out)

    ctrl = daily.copy()                                                     # kontrol: kesim ÖNCESİ veri değişirse çıktı değişir
    recent = (ctrl["date"] <= cut) & (ctrl["date"] > cut - pd.Timedelta(days=20))
    ctrl.loc[recent, "qty"] *= 1.5
    cl = lines.copy()
    cl.loc[(cl["date"] <= cut) & (cl["date"] > cut - pd.Timedelta(days=20)), "qty"] *= 1.5
    assert np.abs(predict_stock(ctrl, cl, cut, 28, cfg)["pred"].to_numpy() - base["pred"].to_numpy()).max() > 0.1


def test_stock_decomposes_and_respects_calendar():
    from src.models.stock import predict_base, predict_bulk, predict_stock
    cfg = _fast_stock_cfg()
    daily, lines = _demo_with_bulk()
    daily.loc[daily["date"].dt.dayofweek == 6, "is_open"] = 0               # pazarlar kapalı (takvim önceden bilinir)
    cut = daily["date"].max() - pd.Timedelta(days=28)
    tot = predict_stock(daily, lines, cut, 28, cfg)
    b, bu = predict_base(daily, lines, cut, 28, cfg), predict_bulk(daily, lines, cut, 28, cfg)
    m = tot.merge(b, on=["item_id", "date"], suffixes=("", "_b")).merge(bu, on=["item_id", "date"], suffixes=("", "_u"))
    assert np.allclose(m["pred"], m["pred_b"] + cfg["stock"]["lam"] * m["pred_u"])
    cal = daily[daily["date"] > cut][["item_id", "date", "is_open"]].merge(tot, on=["item_id", "date"])
    assert (cal.loc[cal["is_open"] == 0, "pred"] == 0).all() and (cal.loc[cal["is_open"] == 1, "pred"] > 0).any()
    assert bu["pred"].sum() > 0                                             # eşik üstü kalemler bulundu


def test_wape_week_store_unit():
    d = pd.date_range("2020-01-02", periods=28)
    df = pd.DataFrame({"date": np.tile(d, 2), "item_id": np.repeat(["a", "b"], 28), "y": 1.0, "pred": 1.0})
    assert wape_week_store(df) == 0.0
    df.loc[df["item_id"] == "a", "pred"] = 3.0          # ürün a her gün +2: blok toplamı (2 ürün) 14 gerçek, 28 tahmin
    assert np.isclose(wape_week_store(df), 100.0)
    df["pred"] = np.where(df["item_id"] == "a", 0.0, 2.0)  # ürünler birbirini götürür: mağaza toplamı tutar
    assert wape_week_store(df) == 0.0                   # (ürün düzeyinde hata var, mağaza toplamında yok)


def test_stock_in_backtest_and_fallback():
    cfg = _fast_stock_cfg()
    cfg["models"]["lightgbm"]["n_estimators"] = 20
    daily, lines = _demo_with_bulk()
    preds, summary = backtest(daily, cfg, ["ensemble_total", "stock"], lines=lines)
    assert {"stock", "ensemble_total", "ma_28_open", "ma_28"} <= set(summary.index)
    assert list(summary.columns[:7]) == ["MAE", "RMSE", "MAPE", "WAPE", "Bias", "WAPE_28g", "WEEK_STORE_WAPE"]
    assert summary["WEEK_STORE_WAPE"].notna().all() and (preds["pred"] >= 0).all()
    st = preds[preds["model"] == "stock"]
    assert st["pred"].sum() != preds[preds["model"] == "ensemble_total"]["pred"].sum()
    # kalem tablosu yoksa: stock satırı ensemble_total ile aynı olmalı
    p2, _ = backtest(daily, cfg, ["ensemble_total", "stock"], lines=None, baselines=False)
    a = p2[p2["model"] == "stock"].sort_values(["item_id", "date"])["pred"].to_numpy()
    b = p2[p2["model"] == "ensemble_total"].sort_values(["item_id", "date"])["pred"].to_numpy()
    assert np.allclose(a, b)


def test_ma_28_open_baseline():
    from src.evaluation.backtest import run_baselines
    df = make_demo_data(n_items=2, days=120)
    df.loc[df["date"].dt.dayofweek == 6, ["qty", "is_open"]] = 0
    cut = df["date"].max() - pd.Timedelta(days=28)
    p = run_baselines(df, cut, 28)
    q = p[p["model"] == "ma_28_open"]
    h = df[(df["date"] <= cut) & (df["is_open"] == 1)].sort_values("date")
    lvl = h.groupby("item_id")["qty"].apply(lambda s: s.tail(28).mean())
    fut = df[df["date"] > cut]
    exp = fut["item_id"].map(lvl).to_numpy() * fut["is_open"].to_numpy()
    assert np.allclose(q.sort_values(["item_id", "date"])["pred"].to_numpy(),
                       exp[np.lexsort((fut["date"].to_numpy(), fut["item_id"].to_numpy()))])


# ----------------------------------------------------------------------------- Tur 3: stock tatil faktörü
def _holiday_series():
    """Sentetik mağaza serisi: 2009-12-01 → 2010-12-31, günlük 100; her yıl 15-31 Aralık arası 20 (yılda bir kez dip)."""
    dates = pd.date_range("2009-12-01", "2010-12-31")
    q = np.full(len(dates), 100.0)
    q[(dates.month == 12) & (dates.day >= 15)] = 20.0
    return pd.DataFrame({"date": dates, "qty": q, "is_open": 1})


def test_holiday_factor_learns_only_from_pre_cut_and_is_one_outside_window():
    from src.models.stock import holiday_factors
    cfg = load_config()
    cfg["stock"]["holiday"].update(enabled=True, half_width=0, max_years=1, min_ref_open=7, shrink=1.0, lo=0.0, hi=5.0)
    s = _holiday_series()
    cut = pd.Timestamp("2010-12-09")
    fut = pd.date_range(cut + pd.Timedelta(days=1), periods=28)
    f = holiday_factors(s, cut, fut, cfg, 28)
    assert np.isclose(f[pd.Timestamp("2010-12-20")], 0.2)          # geçen yıl 20/100 (referans: 2009-12-09 öncesi 9 gün = 100)
    assert np.isclose(f[pd.Timestamp("2010-12-12")], 1.0)
    # kesimden sonraki veri değiştirilirse faktör DEĞİŞMEMELİ (kesim sonrası sızıntı yok)
    s2 = s.copy()
    s2.loc[s2["date"] > cut, "qty"] = 9999.0
    f2 = holiday_factors(s2, cut, fut, cfg, 28)
    assert all(np.isclose(f[d], f2[d]) for d in fut)
    # kesim öncesi (geçen yılın penceresi) değişirse faktör değişmeli
    s3 = s.copy()
    s3.loc[(s3["date"] >= "2009-12-15") & (s3["date"] <= "2009-12-31"), "qty"] = 50.0
    assert np.isclose(holiday_factors(s3, cut, fut, cfg, 28)[pd.Timestamp("2010-12-20")], 0.5)
    # pencere dışı (Şubat) ve geçmiş verisi olmayan kesim: f = 1
    out = holiday_factors(s, pd.Timestamp("2010-02-05"), pd.date_range("2010-02-06", periods=28), cfg, 28)
    assert all(v == 1.0 for v in out.values())
    out = holiday_factors(s, pd.Timestamp("2009-12-09"), pd.date_range("2009-12-10", periods=28), cfg, 28)
    assert all(v == 1.0 for v in out.values())                      # geçen yıl verisi yok


def test_stock_holiday_off_window_unchanged():
    """Pencere dışı kesimde (tatil düzeltmesi açık/kapalı) stock çıktısı bire bir aynı olmalı."""
    from src.models.stock import predict_stock
    cfg = _fast_stock_cfg()
    daily, lines = _demo_with_bulk()
    cut = daily["date"].min() + pd.Timedelta(days=200)              # 2023-07-20 → ufuk 2023-08-17: tatil penceresi dışı
    fut = pd.concat([daily[daily["date"] <= cut], daily[daily["date"] > cut].assign(qty=np.nan, price=np.nan)])
    cfg["stock"]["holiday"]["enabled"] = False
    a = predict_stock(fut, lines, cut, 28, cfg)
    cfg["stock"]["holiday"]["enabled"] = True
    b = predict_stock(fut, lines, cut, 28, cfg)
    assert np.allclose(a["pred"].to_numpy(), b["pred"].to_numpy())
