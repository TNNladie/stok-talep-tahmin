"""Haftalık doğrudan çok ufuklu (direct multi-horizon) öznitelik üretimi.

Her örnek = (ürün, çapa haftası t, ufuk h). Öznitelikler yalnızca week <= t verisinden hesaplanır;
hedef t+h haftasındaki qty'dir. Eğitim ve tahmin aynı ``_make_features`` fonksiyonunu kullanır,
böylece iki tarafın öznitelikleri birebir aynı hesaplanır.
"""
import numpy as np
import pandas as pd

WEEK = pd.Timedelta(weeks=1)
LAGS = tuple(range(1, 9))
WINDOWS = (4, 8, 13, 26)
MAX_H = 26  # yıl öncesi öznitelikler (hedef-52 <= t, hedef-51 <= t) için ufuk üst sınırı

# Öznitelik grupları (ablasyon için)
GROUPS: dict[str, list[str]] = {
    "lags": [f"lag_{k}" for k in LAGS],
    "roll": [f"{s}_{w}" for w in WINDOWS for s in ("mean", "median", "std", "max")],
    "ewm": ["ewm_03", "ewm_01"],
    "zero": ["zero_share_13"],
    "trend": ["trend_4_26"],
    "orders": ["orders_mean_4", "orders_mean_13", "cust_mean_4", "cust_mean_13", "units_per_order_13"],
    "store": ["store_mean_4", "store_mean_13", "item_share_13"],
    "price": ["price_last", "price_rel_26"],
    "calendar": ["woy", "month", "weeks_to_xmas", "xmas_closure", "q4"],
    "yearago": ["ya_qty", "ya_mean3", "ya_store_idx", "ya_item_idx"],
}
# Ürünün seviyesini taşıyan (adet cinsinden) öznitelikler: ölçekli hedefte s'ye bölünür
LEVEL_COLS = (
    GROUPS["lags"]
    + GROUPS["roll"]
    + GROUPS["ewm"]
    + ["ya_qty", "ya_mean3", "orders_mean_4", "orders_mean_13", "cust_mean_4", "cust_mean_13", "units_per_order_13"]
)
ALL_FEATURES: list[str] = [c for g in GROUPS.values() for c in g]


def _wide(history: pd.DataFrame, col: str, weeks: pd.DatetimeIndex, items: pd.Index, fill: float = 0.0) -> pd.DataFrame:
    """Hafta x ürün matrisi (tam hafta aralığı; eksik hücreler fill)."""
    p = history.pivot_table(index="week", columns="item_id", values=col, aggfunc="first")
    return p.reindex(index=weeks, columns=items).fillna(fill)


def _roll(df: pd.DataFrame, w: int, fn: str, min_periods: int = 1) -> np.ndarray:
    return getattr(df.rolling(w, min_periods=min_periods), fn)().to_numpy()


def _anchor_matrices(history: pd.DataFrame, weeks: pd.DatetimeIndex, items: pd.Index) -> dict[str, np.ndarray]:
    """Her (hafta, ürün) hücresi için yalnızca o haftaya kadarki veriden hesaplanan öznitelikler (T x N)."""
    q = _wide(history, "qty", weeks, items)
    orders = _wide(history, "n_orders", weeks, items)
    cust = _wide(history, "n_customers", weeks, items)
    price = _wide(history, "price", weeks, items, fill=np.nan).ffill()
    store = history.groupby("week")["store_qty"].first().reindex(weeks).fillna(0.0)
    f: dict[str, np.ndarray] = {}
    for k in LAGS:
        f[f"lag_{k}"] = q.shift(k - 1).to_numpy()  # lag_1 = çapa haftasının kendisi
    for w in WINDOWS:
        f[f"mean_{w}"] = _roll(q, w, "mean")
        f[f"median_{w}"] = _roll(q, w, "median")
        f[f"std_{w}"] = _roll(q, w, "std", 2)
        f[f"max_{w}"] = _roll(q, w, "max")
    f["ewm_03"] = q.ewm(alpha=0.3, adjust=False).mean().to_numpy()
    f["ewm_01"] = q.ewm(alpha=0.1, adjust=False).mean().to_numpy()
    f["zero_share_13"] = _roll((q == 0).astype(float), 13, "mean")
    f["trend_4_26"] = (f["mean_4"] + 1.0) / (f["mean_26"] + 1.0)
    f["orders_mean_4"] = _roll(orders, 4, "mean")
    f["orders_mean_13"] = _roll(orders, 13, "mean")
    f["cust_mean_4"] = _roll(cust, 4, "mean")
    f["cust_mean_13"] = _roll(cust, 13, "mean")
    f["units_per_order_13"] = _roll(q, 13, "sum") / np.maximum(_roll(orders, 13, "sum"), 1.0)
    s4 = store.rolling(4, min_periods=1).mean().to_numpy()
    s13 = store.rolling(13, min_periods=1).mean().to_numpy()
    f["store_mean_4"] = np.repeat(s4[:, None], len(items), axis=1)
    f["store_mean_13"] = np.repeat(s13[:, None], len(items), axis=1)
    f["item_share_13"] = _roll(q, 13, "sum") / np.maximum(s13[:, None] * 13, 1.0)
    f["price_last"] = price.to_numpy()
    f["price_rel_26"] = price.to_numpy() / price.rolling(26, min_periods=1).mean().to_numpy()
    f["scale"] = f["mean_13"] + 1.0  # ölçekli hedef için s
    f["_q"] = q.to_numpy()
    f["_store"] = np.repeat(store.to_numpy()[:, None], len(items), axis=1)
    return f


def _calendar(target: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Hedef haftanın (pazartesi başlangıçlı) takvim öznitelikleri; önceden bilinir."""
    woy = target.isocalendar().week.to_numpy().astype(float)
    month = target.month.to_numpy().astype(float)
    # Noel'e hafta farkı: hedef yılın 25 Aralık'ı (işaretli)
    xmas = pd.to_datetime([f"{y}-12-25" for y in target.year])
    wtx = ((xmas - target).days / 7.0).to_numpy()
    # Hafta [pazartesi, pazar] içinde 24 Aralık - 1 Ocak aralığından herhangi bir gün var mı
    closure = np.zeros(len(target))
    for d in range(7):
        day = target + pd.Timedelta(days=d)
        closure = np.maximum(closure, (((day.month == 12) & (day.day >= 24)) | ((day.month == 1) & (day.day == 1))).astype(float))
    return {"woy": woy, "month": month, "weeks_to_xmas": wtx, "xmas_closure": closure, "q4": (month >= 10).astype(float)}


def _make_features(history: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """samples: item_id, anchor (çapa haftası), h. Çıktı: samples + tüm öznitelikler (+ scale).

    Çapa özniteliklerinin tamamı week <= anchor verisinden gelir; yıl öncesi öznitelikler
    hedef-53..hedef-51 haftalarını kullanır ve h <= MAX_H için hedef-51 <= anchor olduğundan sızıntısızdır.
    """
    assert samples["h"].max() <= MAX_H
    weeks = pd.date_range(history["week"].min(), history["week"].max(), freq="W-MON")
    items = pd.Index(sorted(history["item_id"].unique()))
    mats = _anchor_matrices(history, weeks, items)
    ai = weeks.get_indexer(samples["anchor"])
    ji = items.get_indexer(samples["item_id"])
    assert (ai >= 0).all(), "çapa haftası history içinde yok"
    h = samples["h"].to_numpy()
    ok_item = ji >= 0
    jj = np.where(ok_item, ji, 0)
    out = samples.copy()
    for name, m in mats.items():
        if name.startswith("_"):
            continue
        v = m[ai, jj]
        out[name] = np.where(ok_item, v, np.nan)
    q, st = mats["_q"], mats["_store"]
    T = len(weeks)
    ti = ai + h - 52  # hedefin bir yıl öncesi (indeks)
    ok = (ti - 1 >= 0) & (ti + 1 <= ai) & ok_item
    tc = np.clip(ti, 1, T - 2)
    out["ya_qty"] = np.where(ok, q[tc, jj], np.nan)
    ya_mean3 = (q[tc - 1, jj] + q[tc, jj] + q[tc + 1, jj]) / 3
    out["ya_mean3"] = np.where(ok, ya_mean3, np.nan)
    # Mağaza mevsim endeksi: hedef-52 civarı / (t-52'de biten 13 haftalık ortalama)
    cs = np.vstack([np.zeros((1, st.shape[1])), np.cumsum(st, axis=0)])[:, 0]  # (T+1,) mağaza kümülatif
    cq = np.vstack([np.zeros((1, q.shape[1])), np.cumsum(q, axis=0)])  # (T+1, N)
    e = ai - 52  # t-52 indeksi
    ok2 = ok & (e - 12 >= 0)
    ec = np.clip(e, 12, T - 1)
    st_ya = (st[tc - 1, 0] + st[tc, 0] + st[tc + 1, 0]) / 3
    st_den = (cs[ec + 1] - cs[ec - 12]) / 13
    out["ya_store_idx"] = np.where(ok2, (st_ya + 1.0) / (st_den + 1.0), np.nan)
    it_den = (cq[ec + 1, jj] - cq[ec - 12, jj]) / 13
    out["ya_item_idx"] = np.where(ok2, (ya_mean3 + 1.0) / (it_den + 1.0), np.nan)
    target = pd.DatetimeIndex(samples["anchor"]) + pd.to_timedelta(h * 7, unit="D")
    for k, v in _calendar(target).items():
        out[k] = v
    return out


def build_training_frame(history: pd.DataFrame, horizon: int, min_anchor: int = 8) -> pd.DataFrame:
    """Tüm (ürün, çapa, h) örnekleri; yalnızca çapa+h <= origin olanlar. Sütunlar: item_id, anchor, week, h, y, öznitelikler."""
    origin = history["week"].max()
    weeks = pd.date_range(history["week"].min(), origin, freq="W-MON")
    items = sorted(history["item_id"].unique())
    parts = []
    for h in range(1, horizon + 1):
        anchors = weeks[min_anchor : len(weeks) - h]
        parts.append(
            pd.DataFrame(
                {
                    "item_id": np.repeat(items, len(anchors)),
                    "anchor": np.tile(anchors, len(items)),
                    "h": h,
                }
            )
        )
    samples = pd.concat(parts, ignore_index=True)
    feats = _make_features(history, samples)
    feats["week"] = feats["anchor"] + pd.to_timedelta(feats["h"] * 7, unit="D")
    assert (feats["week"] <= origin).all(), "eğitimde origin sonrası hedef var"
    qty = history.set_index(["item_id", "week"])["qty"]
    feats["y"] = qty.reindex(pd.MultiIndex.from_frame(feats[["item_id", "week"]])).to_numpy()
    feats = feats.dropna(subset=["y"]).reset_index(drop=True)
    return feats


def build_future_frame(history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """future (item_id, week, h) için origin'de (= history son haftası) çapalanmış öznitelikler; satır sırası korunur."""
    origin = history["week"].max()
    s = future[["item_id", "h"]].copy().reset_index(drop=True)
    s["anchor"] = origin
    feats = _make_features(history, s)
    feats["week"] = future["week"].to_numpy()
    assert (feats["week"] == feats["anchor"] + pd.to_timedelta(feats["h"] * 7, unit="D")).all()
    return feats
