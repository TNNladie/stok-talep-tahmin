"""28 günlük TOPLAM talep modeli ("ensemble_total") — stok politikası için ikinci çıktı.

Günlük model (ensemble) MAE'de en iyidir ama toplam talebi düşük tahmin eder (Bias ~0.4-0.5).
Stok politikası tedarik süresi boyunca TOPLAM talebi kullandığından, ürün başına ufuk toplamı T̂
ayrıca tahmin edilir ve final günlük profilin üzerine dağıtılır:

    T̂_ürün = K · mean(kaynaklar),  kaynaklar = {Poisson toplamı, MA-28 (açık gün) × açık gün, doğrudan toplam modeli}
    gün    = final_gün · (T̂ / Σ final)^β

K ve β doğrulama katlarında seçildi (experiments/r2_a4); sabitler configs/config.yaml `total:` bölümündedir.
Bu modül harness'e ve önbelleğe bağımlı değildir; hiçbir dosya yazmaz.

Sızıntı güvenceleri: (1) kesim sonrası qty/price her giriş noktasında NaN yapılır; (2) toplam modelinin
eğitim kesimleri c' = kesim − ufuk − 7j (aynı haftanın günü) olup c' + ufuk ≤ kesim koşulu assert ile
denetlenir; öznitelikler yalnızca ≤ c' verisini kullanır (gelecekte yalnızca mağaza takvimi is_open bilinir).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.clean import ensure_is_open
from src.features.build import add_features, feature_columns
from src.models.ml import SeedBag, time_weights

TOTAL_FEATS = ["r_mean28", "r_med28", "r_mean56p", "r_med91", "r_long", "r_yoy", "r_yoy_prev", "cv91", "nz28", "store_r"]


def mask_future(daily: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Kesimden sonraki qty ve price değerlerini NaN yapar (takvim/is_open korunur)."""
    cutoff = pd.Timestamp(cutoff)
    fut = daily["date"] > cutoff
    if not fut.any():
        return daily
    out = daily.copy()
    out.loc[fut, "qty"] = np.nan
    if "price" in out:
        out.loc[fut, "price"] = np.nan
    return out


def _wide(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = ensure_is_open(df)                       # is_open yoksa (ör. yüklenen CSV) satış takvimi ile türetilir
    q = df.pivot(index="date", columns="item_id", values="qty").sort_index()
    o = df.pivot(index="date", columns="item_id", values="is_open").sort_index().fillna(1)
    return q, o


def build_samples(df: pd.DataFrame, cuts, horizon: int, with_target: bool = True,
                  min_history_days: int = 91) -> pd.DataFrame:
    """Her (ürün, kesim) için toplam modeli öznitelikleri (ve with_target ise gerçek ufuk toplamı T).

    df: item_id, date, qty, is_open sütunlu tablo; qty'si kesim sonrası NaN olabilir.
    Öznitelikler kesim c'ye kadar olan veriden hesaplanır; gelecekte yalnızca is_open takvimi kullanılır.
    Oranlar `base` = (son 91 açık gün ortalaması × ufuktaki açık gün sayısı) ile normalleştirilir."""
    q, o = _wide(df)
    store = q.sum(axis=1, min_count=1)
    rows = []
    for c in cuts:
        h, ho = q.loc[:c], o.loc[:c]
        if len(h) < min_history_days:
            continue
        w28, w91, w56 = h.iloc[-28:], h.iloc[-91:], h.iloc[-56:-28]
        o28, o91 = ho.iloc[-28:], ho.iloc[-91:]
        fut_idx = pd.date_range(c + pd.Timedelta(days=1), periods=horizon)
        n_open_t = o.reindex(fut_idx).sum()                     # mağaza takvimi önceden bilinir
        yq = q.reindex(fut_idx - pd.Timedelta(days=364))        # geçen yıl aynı pencere
        yoy = yq.sum() if yq.notna().all().all() else yq.sum() * np.nan
        yp = q.reindex(pd.date_range(c - pd.Timedelta(days=horizon - 1), periods=horizon) - pd.Timedelta(days=364))
        yoy_prev = yp.sum() if yp.notna().all().all() else yp.sum() * np.nan

        def per_open(win, ow, f):
            return getattr(win.where(ow == 1), f)()

        mean28o, med28o = per_open(w28, o28, "mean"), per_open(w28, o28, "median")
        mean91o, med91o = per_open(w91, o91, "mean"), per_open(w91, o91, "median")
        mean56o = per_open(w56, ho.iloc[-56:-28], "mean")
        longm = h.where(ho == 1).mean()
        base = mean91o.clip(lower=1e-3) * n_open_t
        d = pd.DataFrame({
            "item_id": q.columns, "cut": c, "base": base.values,
            "r_mean28": (mean28o * n_open_t / base).values,
            "r_med28": (med28o * n_open_t / base).values,
            "r_mean56p": (mean56o * n_open_t / base).values,
            "r_med91": (med91o * n_open_t / base).values,
            "r_long": (longm * n_open_t / base).values,
            "r_yoy": yoy.values / base.values,
            "r_yoy_prev": yoy_prev.values / base.values,
            "cv91": (w91.where(o91 == 1).std() / mean91o.clip(lower=1e-3)).values,
            "nz28": ((w28 > 0).sum() / o28.sum().clip(lower=1)).values,
            "n_open_t": n_open_t.values,
            "month": c.month, "woy": c.isocalendar()[1],
            "store_r": float(store.loc[:c].iloc[-28:].sum() / max(store.loc[:c].iloc[-91:].sum() / 91 * 28, 1e-3)),
        })
        if with_target:
            d["T"] = q.reindex(fut_idx).sum(min_count=horizon).values
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


class TotalModel:
    """Eğitilmiş toplam modeli: Poisson-günlük torbası + doğrudan toplam modelleri (kayıt için pickle'lanabilir)."""

    def __init__(self, cutoff, horizon: int, total_cfg: dict, poisson: SeedBag | None,
                 poisson_cols: list[str] | None, direct: list | None):
        self.cutoff, self.horizon, self.total_cfg = pd.Timestamp(cutoff), horizon, total_cfg
        self.poisson, self.poisson_cols, self.direct = poisson, poisson_cols, direct

    def source_totals(self, daily: pd.DataFrame, feat: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
        """Kaynak başına ürün bazında ufuk toplamı tahmini (sütunlar: kullanılan kaynaklar)."""
        tc, cut, h = self.total_cfg, self.cutoff, self.horizon
        daily = mask_future(daily, cut)
        items = pd.Index(sorted(daily["item_id"].unique()))
        out = {}
        if "poisson" in tc["sources"]:
            if feat is None:
                feat = _features(daily, cfg)
            test = feat[(feat["date"] > cut) & (feat["date"] <= cut + pd.Timedelta(days=h))]
            p = np.clip(self.poisson.predict(test[self.poisson_cols].fillna(0)), 0, None) * test["is_open"].to_numpy()
            out["poisson"] = pd.Series(p, index=test["item_id"].to_numpy()).groupby(level=0).sum()
        if "ma28" in tc["sources"]:
            w = tc.get("ma_window", 28)
            # son w günün AÇIK günlerindeki ortalama × ufuktaki açık gün sayısı (kapalı günler talep üretmez)
            q, o = _wide(daily)
            qh, oh = q.loc[:cut].iloc[-w:], o.loc[:cut].iloc[-w:]
            n_open = o.reindex(pd.date_range(cut + pd.Timedelta(days=1), periods=h)).sum()
            out["ma28"] = (qh.where(oh == 1).mean().fillna(0) * n_open)
        if "total_model" in tc["sources"] and self.direct:
            S = build_samples(daily, [cut], h, with_target=False, min_history_days=tc["total_model"].get("min_history_days", 91))
            r = np.mean([m.predict(S[TOTAL_FEATS]) for m in self.direct], axis=0)
            out["total_model"] = pd.Series(np.clip(r, 0, None) * S["base"].to_numpy(), index=S["item_id"].to_numpy())
        return pd.DataFrame({k: v.reindex(items) for k, v in out.items()})

    def level(self, daily: pd.DataFrame, feat: pd.DataFrame | None, cfg: dict) -> pd.Series:
        """Ürün başına ufuk toplamı T̂ = K · kaynakların ortalaması."""
        return self.total_cfg["k"] * self.source_totals(daily, feat, cfg).mean(axis=1)


def _features(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    fc = cfg["forecast"]
    return add_features(daily, fc["lags"], fc["rolling_windows"], fc["horizon"])


def fit_total_model(daily: pd.DataFrame, cutoff, cfg: dict, feat: pd.DataFrame | None = None) -> TotalModel:
    """Kesime kadar bilinen veriyle toplam modelini eğitir.

    daily: item_id, date, qty, price, is_open (gelecek satırları olabilir; qty'leri kullanılmaz).
    feat: isteğe bağlı hazır add_features çıktısı (Poisson için; yoksa daily'den üretilir).
    Önbellek veya dosya yazımı yoktur."""
    from src.evaluation.backtest import train_matrix  # döngüsel içe aktarmayı önlemek için yerel

    tc, h, cutoff = cfg["total"], cfg["forecast"]["horizon"], pd.Timestamp(cutoff)
    daily = mask_future(daily, cutoff)
    src = tc["sources"]
    poisson = cols = direct = None

    if "poisson" in src:
        pc = tc["poisson"]
        if feat is None:
            feat = _features(daily, cfg)
        cols = feature_columns(feat)
        train = train_matrix(feat, cutoff)
        params = dict(cfg["models"]["lightgbm"])
        params["objective"] = "poisson"
        params.pop("tweedie_variance_power", None)
        poisson = SeedBag("lightgbm", params, pc.get("seeds", [42]))
        poisson.fit(train[cols].fillna(0), train["qty"], sample_weight=time_weights(train["date"], pc.get("half_life_days")))

    if "total_model" in src:
        tm = tc["total_model"]
        # eğitim kesimleri: kesimle aynı haftanın günü, hedef penceresi c'+ufuk <= kesim
        cands = [cutoff - pd.Timedelta(days=h + 7 * k) for k in range(tm.get("max_cuts", 200))][::-1]
        cands = [c for c in cands if c >= daily["date"].min() + pd.Timedelta(days=tm.get("min_history_days", 91))]
        S = build_samples(daily, cands, h, with_target=True, min_history_days=tm.get("min_history_days", 91))
        if len(S):
            S = S.dropna(subset=["T"])
            S = S[S["base"] > 0.01]
        if len(S):
            assert (S["cut"] + pd.Timedelta(days=h) <= cutoff).all(), "sızıntı: eğitim hedef penceresi kesimi aşıyor"
            S = S.assign(y=(S["T"] / S["base"]).clip(upper=tm.get("clip_ratio", 4.0)))
            hl = tm.get("half_life_days")
            w = 0.5 ** ((cutoff - S["cut"]).dt.days.to_numpy() / hl) if hl else None
            direct = []
            for s in tm.get("seeds", [0]):
                m = lgb.LGBMRegressor(random_state=s, **tm["params"])
                m.fit(S[TOTAL_FEATS], S["y"], sample_weight=w)
                direct.append(m)
    return TotalModel(cutoff, h, tc, poisson, cols, direct)


def distribute_total(final_pred: pd.DataFrame, level: pd.Series, beta: float) -> pd.DataFrame:
    """gün = final · (T̂/Σfinal)^β. Σfinal = 0 olan ürünlerde oran 1 (kapalı günler 0 kalır)."""
    fs = final_pred.groupby("item_id")["pred"].transform("sum")
    ratio = (final_pred["item_id"].map(level) / fs.where(fs > 0)).fillna(1.0)
    out = final_pred[["item_id", "date", "pred"]].copy()
    out["pred"] = final_pred["pred"].to_numpy() * ratio.to_numpy() ** beta
    return out


def predict_total(daily: pd.DataFrame, cutoff, horizon: int, final_pred: pd.DataFrame, cfg: dict,
                  model: TotalModel | None = None, feat: pd.DataFrame | None = None) -> pd.DataFrame:
    """Toplam çıktı: final günlük tahmini T̂ ile ölçekleyip günlere dağıtır.

    daily: gelecek satırları (qty=NaN, is_open biliniyor) içeren tablo; final_pred: item_id, date, pred.
    model verilmezse kesime göre eğitilir. Dönüş: item_id, date, pred (>= 0)."""
    cutoff = pd.Timestamp(cutoff)
    if model is None:
        model = fit_total_model(daily, cutoff, cfg, feat)
    assert model.cutoff == cutoff and model.horizon == horizon, "model başka bir kesim/ufuk için eğitilmiş"
    level = model.level(daily, feat, cfg)
    return distribute_total(final_pred, level, cfg["total"]["beta"])
