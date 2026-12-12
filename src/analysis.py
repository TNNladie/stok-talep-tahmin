"""Analiz çıktıları: segment hataları, artık normalliği ve SHAP özellik önemi.

Kullanım:
    python -m src.analysis

Çıktılar: results/{segment_metrics,residual_normality,shap_importance}.csv ve
reports/figures/{segment_hata,artik_dagilimi,shap_ozet}.png. Mevcut model/sonuç dosyalarını değiştirmez.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.config import ROOT, load_config  # noqa: E402
from src.evaluation.metrics import bias, mase, total_wape, wape  # noqa: E402
from src.features.weekly import GROUPS  # noqa: E402

FIG = ROOT / "reports" / "figures"
RES = ROOT / "results"
MODELS = ["lgbm_ens", "mmed_8", "croston_sba", "ma_8"]
# Okabe-Ito (renk körü dostu)
RENKLER = {"lgbm_ens": "#0072B2", "mmed_8": "#E69F00", "croston_sba": "#009E73", "ma_8": "#CC79A7"}
SEGMENT_ADLARI = {"talep_sinifi": "Talep sınıfı", "hacim_tercili": "Hacim terciliği", "toptan_tercili": "Toptan payı terciliği"}
TERCIL_ETIKET = ["düşük", "orta", "yüksek"]
SEED = 42


def _ozellik_aciklamalari() -> dict[str, str]:
    """Öznitelik adı -> Türkçe kısa açıklama."""
    a: dict[str, str] = {"h": "Tahmin ufku (hafta)", "log_scale": "Ürün ölçeği (log)", "item_id": "Ürün kimliği"}
    for k in range(1, 9):
        a[f"lag_{k}"] = f"{k} hafta önceki talep" if k > 1 else "Çapa haftası talebi"
    for w in (4, 8, 13, 26):
        a[f"mean_{w}"] = f"{w} haftalık ortalama talep"
        a[f"median_{w}"] = f"{w} haftalık medyan talep"
        a[f"std_{w}"] = f"{w} haftalık talep std. sapması"
        a[f"max_{w}"] = f"{w} haftalık en yüksek talep"
    a.update(
        ewm_03="Üstel ağırlıklı ort. (alfa 0.3)",
        ewm_01="Üstel ağırlıklı ort. (alfa 0.1)",
        zero_share_13="Son 13 haftada sıfır talep payı",
        trend_4_26="Kısa/uzun ortalama oranı (4/26 hf.)",
        orders_mean_4="4 haftalık ort. sipariş sayısı",
        orders_mean_13="13 haftalık ort. sipariş sayısı",
        cust_mean_4="4 haftalık ort. müşteri sayısı",
        cust_mean_13="13 haftalık ort. müşteri sayısı",
        units_per_order_13="Sipariş başına adet (13 hf.)",
        store_mean_4="Mağaza 4 haftalık ort. hacmi",
        store_mean_13="Mağaza 13 haftalık ort. hacmi",
        item_share_13="Ürünün mağaza hacmi payı (13 hf.)",
        price_last="Son birim fiyat",
        price_rel_26="Fiyat / 26 haftalık ort. fiyat",
        woy="Yılın haftası",
        month="Ay",
        weeks_to_xmas="Noel'e kalan hafta",
        xmas_closure="Yılbaşı kapanış haftası",
        q4="Son çeyrek (Eki-Ara)",
        ya_qty="Geçen yıl aynı hafta talebi",
        ya_mean3="Geçen yıl 3 haftalık ort. talep",
        ya_store_idx="Geçen yıl mağaza mevsim endeksi",
        ya_item_idx="Geçen yıl ürün mevsim endeksi",
    )
    return a


OZELLIK_ACIKLAMA = _ozellik_aciklamalari()


# ---------------------------------------------------------------- a) segment analizi
def tercil_etiketi(x: pd.Series) -> pd.Series:
    """Seriyi eşit sıklıklı üç gruba (düşük/orta/yüksek) böler; eşit değerler için sıralama kullanılır."""
    return pd.qcut(x.rank(method="first"), 3, labels=TERCIL_ETIKET).astype(str)


def build_segments(items: pd.DataFrame) -> pd.DataFrame:
    """Ürün başına segment etiketleri: talep sınıfı, hacim terciliği (total_qty), toptan payı terciliği (bulk_share)."""
    seg = pd.DataFrame({"item_id": items["item_id"].astype(str).to_numpy()})
    seg["talep_sinifi"] = items["demand_class"].astype(str).to_numpy()
    seg["hacim_tercili"] = tercil_etiketi(items["total_qty"].reset_index(drop=True)).to_numpy()
    seg["toptan_tercili"] = tercil_etiketi(items["bulk_share"].reset_index(drop=True)).to_numpy()
    return seg


def segment_metrics(pred: pd.DataFrame, segments: pd.DataFrame, models: list[str] | None = None) -> pd.DataFrame:
    """Segment x model bazında WAPE, Bias, MASE ve WAPE_4w.

    pred: model, origin, item_id, h, y, pred, scale. segments: item_id + segment sütunları (SEGMENT_ADLARI anahtarları
    veya `segments` içindeki item_id dışındaki tüm sütunlar).
    """
    seg_cols = [c for c in segments.columns if c != "item_id"]
    d = pred[pred["model"].isin(models)] if models else pred
    d = d.merge(segments, on="item_id", how="inner")
    rows = []
    for col in seg_cols:
        for (deger, model), g in d.groupby([col, "model"], sort=True):
            rows.append(
                {
                    "segment_turu": col,
                    "segment": deger,
                    "model": model,
                    "n_urun": g["item_id"].nunique(),
                    "WAPE": wape(g["y"], g["pred"]),
                    "Bias": bias(g["y"], g["pred"]),
                    "MASE": mase(g["y"], g["pred"], g["scale"]),
                    "WAPE_4w": total_wape(g),
                }
            )
    return pd.DataFrame(rows)


def fig_segment(sm: pd.DataFrame, yol) -> None:
    """Segment başına gruplu çubuk grafik: üstte haftalık WAPE, altta WAPE_4w."""
    turler = list(SEGMENT_ADLARI)
    fig, eksen = plt.subplots(2, 3, figsize=(13, 7.2), sharey="row")
    for j, tur in enumerate(turler):
        d = sm[sm["segment_turu"] == tur]
        gruplar = sorted(d["segment"].unique(), key=lambda s: TERCIL_ETIKET.index(s) if s in TERCIL_ETIKET else s)
        n_u = d.groupby("segment")["n_urun"].first()
        for i, olcut in enumerate(["WAPE", "WAPE_4w"]):
            ax = eksen[i, j]
            w = 0.8 / len(MODELS)
            for k, m in enumerate(MODELS):
                v = [d[(d["segment"] == g) & (d["model"] == m)][olcut].iloc[0] for g in gruplar]
                x = np.arange(len(gruplar)) + (k - (len(MODELS) - 1) / 2) * w
                ax.bar(x, v, w, color=RENKLER[m], label=m)
                for xi, vi in zip(x, v):
                    ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(np.arange(len(gruplar)))
            ax.set_xticklabels([f"{g}\n(n={n_u[g]})" for g in gruplar])
            ax.set_ylim(0, max(sm[olcut]) * 1.15)
            if i == 0:
                ax.set_title(SEGMENT_ADLARI[tur])
            if j == 0:
                ax.set_ylabel(f"{olcut} (düşük iyi)")
    tutamac, etiket = eksen[0, 0].get_legend_handles_labels()
    fig.legend(tutamac, etiket, loc="lower center", ncol=len(MODELS), frameon=False)
    fig.suptitle("Test dönemi hata ölçütleri: segmentlere göre", fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(yol, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- b) artık normalliği
def normality_summary(
    z: np.ndarray, item_ids: np.ndarray | None = None, seed: int = SEED, n_sample: int = 500
) -> dict[str, float]:
    """Ölçekli artıkların normallik özeti.

    Çarpıklık, fazla basıklık (normal = 0), rastgele örnekte Shapiro-Wilk, tüm veride D'Agostino K²,
    ürün başına Shapiro p-değerlerinin %5'te reddedilme payı ve %95 kuyruk karşılaştırması.
    """
    z = np.asarray(z, float)
    if item_ids is not None:
        item_ids = np.asarray(item_ids)[np.isfinite(z)]
    z = z[np.isfinite(z)]
    rng = np.random.default_rng(seed)
    ornek = rng.choice(z, size=min(n_sample, len(z)), replace=False)
    sw = stats.shapiro(ornek)
    k2 = stats.normaltest(z)
    out = {
        "n": float(len(z)),
        "ortalama": float(z.mean()),
        "std": float(z.std(ddof=1)),
        "medyan": float(np.median(z)),
        "carpiklik": float(stats.skew(z)),
        "fazla_basiklik": float(stats.kurtosis(z)),
        "shapiro_n": float(len(ornek)),
        "shapiro_W": float(sw.statistic),
        "shapiro_p": float(sw.pvalue),
        "dagostino_K2": float(k2.statistic),
        "dagostino_p": float(k2.pvalue),
        # Normal varsayımla (ortalama + 1.645 std) %5 aşım beklenir; gerçek aşım payı:
        "asim_payi_normal_95": float(np.mean(z > z.mean() + 1.645 * z.std(ddof=1))),
        "gozlenen_q95_std_cinsinden": float((np.quantile(z, 0.95) - z.mean()) / z.std(ddof=1)),
        "gozlenen_q99_std_cinsinden": float((np.quantile(z, 0.99) - z.mean()) / z.std(ddof=1)),
        "gozlenen_q05_std_cinsinden": float((np.quantile(z, 0.05) - z.mean()) / z.std(ddof=1)),
        "mutlak_z_gt3_payi": float(np.mean(np.abs((z - z.mean()) / z.std(ddof=1)) > 3)),
    }
    if item_ids is not None:
        ids = np.asarray(item_ids)
        assert len(ids) == len(z), "item_ids ve artıklar aynı uzunlukta olmalı (NaN içermemeli)"
        pv = [stats.shapiro(g.to_numpy()).pvalue for _, g in pd.Series(z).groupby(ids) if len(g) >= 8 and g.std() > 0]
        pv_a = np.array(pv)
        out.update(
            urun_sayisi=float(len(pv_a)),
            urun_shapiro_red_payi=float(np.mean(pv_a < 0.05)) if len(pv_a) else float("nan"),
            urun_shapiro_medyan_p=float(np.median(pv_a)) if len(pv_a) else float("nan"),
        )
    return out


def fig_artik(z: np.ndarray, ozet: dict[str, float], yol) -> None:
    """Sol: histogram + normal yoğunluk; sağ: normal QQ grafiği (ölçekli h=1 doğrulama artıkları)."""
    z = z[np.isfinite(z)]
    mu, sd = z.mean(), z.std(ddof=1)
    lo, hi = np.quantile(z, [0.005, 0.995])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    a1.hist(z[(z >= lo) & (z <= hi)], bins=60, density=True, color="#56B4E9", edgecolor="white", linewidth=0.3,
            label="Gözlenen artıklar")
    xs = np.linspace(lo, hi, 400)
    a1.plot(xs, stats.norm.pdf(xs, mu, sd), color="#D55E00", lw=2, label=f"Normal (ort={mu:.2f}, std={sd:.2f})")
    a1.axvline(0, color="#444444", lw=0.8, ls="--")
    a1.set_xlabel("Ölçekli artık (y - tahmin) / ölçek")
    a1.set_ylabel("Yoğunluk")
    a1.set_title("Artık dağılımı (uç %1 kırpılmış gösterim)")
    a1.legend(frameon=False, loc="upper right")
    (tq, sq), (egim, kesen, _) = stats.probplot(z, dist="norm")
    a2.scatter(tq, sq, s=5, color="#0072B2", alpha=0.5, label="Gözlenen")
    a2.plot(tq, kesen + egim * tq, color="#D55E00", lw=2, label="Normal referans doğrusu")
    a2.set_xlabel("Normal kuramsal kantiller")
    a2.set_ylabel("Gözlenen kantiller (ölçekli artık)")
    a2.set_title("Normal QQ grafiği")
    a2.legend(frameon=False, loc="upper left")
    a2.text(
        0.97, 0.05,
        f"çarpıklık = {ozet['carpiklik']:.2f}\nfazla basıklık = {ozet['fazla_basiklik']:.2f}\n"
        f"Shapiro p = {ozet['shapiro_p']:.1e}\nD'Agostino p = {ozet['dagostino_p']:.1e}",
        transform=a2.transAxes, ha="right", va="bottom", fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#BBBBBB"},
    )
    fig.suptitle("lgbm_ens, h=1, doğrulama dönemi: ölçekli artıkların normallik incelemesi", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def run_normality(val: pd.DataFrame) -> pd.DataFrame:
    """lgbm_ens h=1 doğrulama artıkları için normallik tablosunu ve şekli üretir."""
    d = val[(val["model"] == "lgbm_ens") & (val["h"] == 1)].dropna(subset=["y", "pred", "scale"])
    d = d[d["scale"] > 0]
    z = ((d["y"] - d["pred"]) / d["scale"]).to_numpy()
    ozet = normality_summary(z, d["item_id"].to_numpy())
    fig_artik(z, ozet, FIG / "artik_dagilimi.png")
    return pd.DataFrame({"olcut": list(ozet), "deger": list(ozet.values())})


# ---------------------------------------------------------------- c) SHAP
def egit_ve_shap(n_orn: int = 5000) -> tuple[pd.DataFrame, np.ndarray, str]:
    """FINAL_CONFIG'teki LightGBM bileşenini (1 tohum) son test origin'ine kadar eğitir ve SHAP değerlerini döndürür.

    Dönüş: (öznitelik matrisi örneği, SHAP matrisi, yöntem adı). SHAP değerleri ölçekli hedef (y / s) uzayındadır.
    """
    from src.features.weekly import build_training_frame
    from src.models.gbm import FINAL_CONFIG, _prepare, fit_model

    cfg = load_config()
    origin = pd.Timestamp(cfg["backtest"]["test"][-1]["end"])
    weekly = pd.read_parquet(ROOT / cfg["data"]["weekly_path"])
    hist = weekly[weekly["week"] <= origin].reset_index(drop=True)
    kw = FINAL_CONFIG["kwargs"]
    fm = fit_model(hist, FINAL_CONFIG["params"], FINAL_CONFIG["target"], 1, **kw)
    tr = build_training_frame(hist, 4)
    x = _prepare(tr, fm["normalize"], fm["cols"], fm["cats"], fm["scale_col"])
    x = x.sample(min(n_orn, len(x)), random_state=SEED).reset_index(drop=True)
    model = fm["models"][0]
    try:
        import shap

        sv = np.asarray(shap.TreeExplainer(model).shap_values(x))
        yontem = f"shap {shap.__version__} TreeExplainer"
    except Exception:  # shap kurulu/çalışır değilse LightGBM yerleşik katkıları (TreeSHAP) kullanılır
        sv = model.predict(x, pred_contrib=True)[:, :-1]
        yontem = "LightGBM pred_contrib=True (yerleşik TreeSHAP)"
    return x, sv, yontem


def shap_onem_tablosu(x: pd.DataFrame, sv: np.ndarray) -> pd.DataFrame:
    """Öznitelik başına ortalama |SHAP|, pay ve öznitelik grubu."""
    grup = {f: g for g, fs in GROUPS.items() for f in fs}
    grup.update(h="ufuk", log_scale="ölçek", item_id="ürün kimliği")
    m = np.abs(sv).mean(axis=0)
    t = pd.DataFrame({"ozellik": x.columns, "aciklama": [OZELLIK_ACIKLAMA.get(c, c) for c in x.columns],
                      "grup": [grup.get(c, "diger") for c in x.columns], "ort_mutlak_shap": m})
    t["pay"] = t["ort_mutlak_shap"] / t["ort_mutlak_shap"].sum()
    return t.sort_values("ort_mutlak_shap", ascending=False).reset_index(drop=True)


def fig_shap(x: pd.DataFrame, sv: np.ndarray, tablo: pd.DataFrame, yol, yontem: str, top: int = 20) -> None:
    """Beeswarm tarzı özet: öznitelik değeri yüzdelik sırasına göre renkli, SHAP değerine göre yatay dağılım."""
    rng = np.random.default_rng(SEED)
    ilk = tablo["ozellik"].head(top).tolist()[::-1]
    fig, ax = plt.subplots(figsize=(10, 8.2))
    cmap = plt.get_cmap("coolwarm")
    sc = None
    for i, f in enumerate(ilk):
        j = list(x.columns).index(f)
        v = sv[:, j]
        y = i + rng.uniform(-0.3, 0.3, len(v))
        if f == "item_id":
            ax.scatter(v, y, s=5, alpha=0.6, color="#888888", linewidths=0)
        else:
            c = x[f].rank(pct=True).fillna(0.5).to_numpy()
            sc = ax.scatter(v, y, c=c, cmap=cmap, vmin=0, vmax=1, s=5, alpha=0.6, linewidths=0)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_yticks(range(len(ilk)))
    ax.set_yticklabels([f"{OZELLIK_ACIKLAMA.get(f, f)} [{f}]" for f in ilk], fontsize=8.5)
    ax.set_xlabel("SHAP değeri (ölçekli hedef y/s üzerindeki etki)")
    ax.set_title(f"lgbm bileşeni: SHAP özeti, ilk {top} öznitelik (n={len(x):,} örnek)", fontweight="bold")
    ax.grid(axis="y", alpha=0)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.03)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["düşük", "yüksek"])
    cb.set_label("Öznitelik değeri (yüzdelik)")
    fig.text(0.01, 0.005, f"Yöntem: {yontem}. Ürün kimliği kategorik olduğundan gri.", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(yol, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- CLI
def main() -> None:
    """Tüm analizleri çalıştırır ve çıktıları yazar."""
    cfg = load_config()
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10, "axes.titlesize": 11})
    items = pd.read_parquet(ROOT / cfg["data"]["items_path"])
    test = pd.read_parquet(RES / "predictions_test.parquet")
    val = pd.read_parquet(RES / "predictions_validation.parquet")

    sm = segment_metrics(test, build_segments(items), MODELS)
    sm.to_csv(RES / "segment_metrics.csv", index=False)
    fig_segment(sm, FIG / "segment_hata.png")
    print(sm.round(3).to_string())

    nt = run_normality(val)
    nt.to_csv(RES / "residual_normality.csv", index=False)
    print(nt.to_string())

    x, sv, yontem = egit_ve_shap()
    tablo = shap_onem_tablosu(x, sv)
    tablo.to_csv(RES / "shap_importance.csv", index=False)
    fig_shap(x, sv, tablo, FIG / "shap_ozet.png", yontem)
    print(yontem)
    print(tablo.head(20).to_string())


if __name__ == "__main__":
    main()
