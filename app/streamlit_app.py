"""Depo Etiketi: haftalık sipariş karar destek paneli (Türkçe).

Çalıştırma: streamlit run app/streamlit_app.py   (önce: make run, make forecast)
Tasarım: reports/tasarim/tasarim_sistemi.md
"""

import html
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Veri/sonuç/şekil klasörlerinin kökü: STOK_ROOT ortam değişkeni (yoksa depo kökü); testler geçici klasör verir
DATA_ROOT = Path(os.environ.get("STOK_ROOT") or ROOT)
import json  # noqa: E402

from src.config import load_config  # noqa: E402
from src.inventory.simulate import monte_carlo_stock  # noqa: E402
from src.ui.logic import (  # noqa: E402
    build_order_table,
    has_quantile_targets,
    risk_label,
    targets,
    to_csv_bytes,
    tr_int,
    tr_pct,
    validate_upload,
)

INK, BLUE, YELLOW, RED, LINE, PAPER = "#16233A", "#3D6FB6", "#F2B705", "#C2412D", "#C5CCD4", "#FBFCFD"
MONO = "IBM Plex Mono, ui-monospace, Menlo, Consolas, monospace"
FILES = {
    "weekly": "data/processed/weekly.parquet",
    "items": "data/processed/items.parquet",
    "forecast": "results/forecast_next_4w.csv",
}
OPTIONAL = {
    "compare": "results/model_comparison_test.csv",
    "ml": "results/ml_karsilastirma_test.csv",
    "cost": "results/stok_maliyet.csv",
    "quantile": "results/quantile_test.csv",
}
MODEL_NAMES = {
    "lgbm": "LightGBM",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "lgbm_ens": "LightGBM topluluğu (panelde)",
    "naive": "Persistence (geçen hafta)",
    "seasonal_naive_52": "Geçen yılın aynı haftası",
    "ma_4": "4 haftalık ortalama",
    "ma_8": "8 haftalık ortalama",
    "ma_13": "13 haftalık ortalama",
    "mmed_8": "8 haftalık medyan",
    "ses": "Üssel düzeltme",
    "croston_sba": "Croston-SBA",
    "seasonal_ma_8": "Mevsimsel ortalama",
}
ML_MODELS = {"lgbm", "xgboost", "random_forest", "lgbm_ens"}
FIGS = [
    ("model_karsilastirma.png", "Modellerin test dönemi hataları: düşük çubuk daha iyi."),
    ("tahmin_araligi.png", "Tahmin aralıklarının gerçeği ne kadar yakaladığı."),
    ("maliyet_karsilastirma.png", "Hizmet düzeyine göre toplam stok maliyeti (elde tutma + stoksuzluk)."),
    ("segment_hata.png", "Talep türüne göre hata: düzensiz ürünlerde hata daha yüksektir."),
]
CHART_WEEKS = 30
MC_RHO_FALLBACK = 0.3  # results/mc_params.json yoksa ardışık haftalar arası kopula korelasyonu
QGRID = {5: 0.05, 10: 0.1, 25: 0.25, 50: 0.5, 75: 0.75, 90: 0.9, 95: 0.95}

st.set_page_config(page_title="Depo Etiketi", page_icon="📦", layout="wide")


@st.cache_data
def load_data() -> dict[str, pd.DataFrame | None]:
    """Gerekli dosyaları okur; eksik isteğe bağlı dosya için None döner."""
    out: dict[str, pd.DataFrame | None] = {}
    out["weekly"] = pd.read_parquet(DATA_ROOT / FILES["weekly"]).assign(week=lambda d: pd.to_datetime(d["week"]))
    out["items"] = pd.read_parquet(DATA_ROOT / FILES["items"])
    out["forecast"] = pd.read_csv(DATA_ROOT / FILES["forecast"], dtype={"item_id": str})
    for k, p in OPTIONAL.items():
        out[k] = pd.read_csv(DATA_ROOT / p) if (DATA_ROOT / p).exists() else None
    return out


@st.cache_data
def load_inventory_cfg() -> dict:
    return load_config()["inventory"]


@st.cache_data
def load_mc_rho() -> tuple[float, bool]:
    """(ardışık haftalar arası kopula korelasyonu, dosyadan mı okundu). Dosya yoksa 0.3 varsayılır."""
    path = DATA_ROOT / "results" / "mc_params.json"
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["rho"]), True
    return MC_RHO_FALLBACK, False


@st.cache_data
def simulate_item(item: str, on_hand: float, order_up_to: float, lead_weeks: int) -> pd.DataFrame:
    """Ürünün 4 haftalık Monte Carlo stok yelpazesi: haftalık q05..q95 kuantillerinden, Gauss kopula bağımlılığıyla."""
    f = load_data()["forecast"].set_index("item_id").loc[item]
    qs = [{lv: float(f[f"forecast_w{h}_q{p:02d}"]) for p, lv in QGRID.items()} for h in range(1, 5)]
    return monte_carlo_stock(qs, on_hand, order_up_to, lead_time_weeks=lead_weeks, rho=load_mc_rho()[0])


@st.cache_data
def cached_order_table(on_hand: tuple, service_pct: int, lead_weeks: int) -> pd.DataFrame:
    return build_order_table(load_data()["forecast"], dict(on_hand), service_pct, lead_weeks, load_inventory_cfg())


def show_empty_state() -> None:
    st.markdown('<div class="wordmark">DEPO ETİKETİ</div>', unsafe_allow_html=True)
    st.info("Henüz tahmin yok. Terminalde `make run` ve `make forecast` çalıştırın.")
    st.stop()


def inject_css() -> None:
    css = (Path(__file__).parent / "theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def short(text: str, n: int = 30) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def sidebar(data: dict, upload: dict | None, upload_sig: str, inv_cols: set[str]) -> tuple[str, float, int, int]:
    """Yan paneli çizer; (ürün, eldeki stok, hizmet düzeyi %, tedarik süresi hafta) döndürür."""
    fc, items, weekly = data["forecast"], data["items"], data["weekly"]
    rank = items.set_index("item_id")["rank"] if "rank" in items.columns else pd.Series(dtype=float)
    codes = sorted(fc["item_id"], key=lambda c: (rank.get(c, 10**6), c))
    desc = fc.set_index("item_id")["description"]
    with st.sidebar:
        st.markdown(
            '<div class="wordmark">DEPO ETİKETİ</div><div class="wordmark-cap">Haftalık sipariş asistanı</div>',
            unsafe_allow_html=True,
        )
        item = st.selectbox(
            "Ürün ara / seç", codes, format_func=lambda c: f"{c} · {short(desc[c])}", placeholder="Kod ya da ad yazın"
        )
        on_hand = st.number_input(
            "Eldeki stok",
            min_value=0,
            value=int((upload or {}).get(item, 0)),
            step=10,
            key=f"stok_{item}_{upload_sig}",
            help="Elinizdeki ve yoldaki sipariş toplamı (adet).",
        )
        sl = (
            st.segmented_control(
                "Hizmet düzeyi",
                [90, 95, 99],
                default=95,
                format_func=lambda v: f"%{v}",
                selection_mode="single",
                help="Talebin yüzde kaçını stoktan karşılamak istediğiniz.",
            )
            or 95
        )
        lead = st.selectbox("Tedarik süresi", [1, 2], format_func=lambda v: f"{v} hafta")
        if lead == 2:
            if "order_up_to_95_l2" in inv_cols:
                st.caption(
                    "2 hafta seçilince koruma süresi 3 haftaya uzar; hedef stok 3 haftalık toplam talebin kuantilinden gelir."
                )
            else:
                st.caption(
                    "Tahmin dosyasında 3 haftalık kuantiller yok (`make forecast` çalıştırın); hedef stok geçici olarak "
                    "normal dağılım yaklaşımıyla hesaplandı, 1 haftalık tedarikten düşük çıkabilir."
                )
        st.markdown(
            f'<div class="data-range"><b>Veri tarihi</b><br>{weekly["week"].min():%Y-%m-%d} – '
            f"{weekly['week'].max():%Y-%m-%d}</div>",
            unsafe_allow_html=True,
        )
    return item, float(on_hand), int(sl), int(lead)


def slip_html(item: str, desc: str, qty: float, on_hand: float, target: float, sl: int, lead: int) -> str:
    """İmza öğe: sipariş fişi. Sipariş gerekiyorsa solda tehlike şeridi, yoksa şeritsiz 'Sipariş gerekmiyor'."""
    head = f'<span class="slip-code">{html.escape(item)}</span> <span class="slip-desc">· {html.escape(desc)}</span>'
    meta = (
        f'<div class="slip-meta">Hizmet düzeyi %{sl} · Tedarik {lead} hf · '
        f"Eldeki {tr_int(on_hand)} · Hedef {tr_int(target)}</div>"
    )
    if qty > 0:
        return (
            f'<div class="slip"><div class="slip-stripe"></div><div class="slip-body">{head}'
            f'<div class="slip-eyebrow">BU HAFTA SİPARİŞ ET</div>'
            f'<div class="slip-qty">{tr_int(qty)}<small>adet</small></div>{meta}</div></div>'
        )
    return (
        f'<div class="slip"><div class="slip-body">{head}<div class="slip-eyebrow">DURUM</div>'
        f'<div class="slip-none">Sipariş gerekmiyor</div>{meta}</div></div>'
    )


def fact_html(label: str, value: str, unit: str = "", sub: str = "", risk: bool = False) -> str:
    small = f"<small>{unit}</small>" if unit else ""
    return (
        f'<div class="fact{" risk" if risk else ""}"><div class="fact-l">{label}</div>'
        f'<div class="fact-v">{value}{small}</div><div class="fact-s">{sub}</div></div>'
    )


def style_axes(fig: go.Figure, ytitle: str, height: int, xfmt: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        hovermode="x unified",
        separators=",.",
        font=dict(family=MONO, size=12, color=INK),
        legend=dict(orientation="h", y=1.14, x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=False, linecolor=LINE, tickfont=dict(family=MONO, size=12), tickformat=xfmt),
        yaxis=dict(
            title=ytitle, showgrid=True, gridcolor=LINE, zeroline=False, tickfont=dict(family=MONO, size=12), tickformat=",.0f"
        ),
    )
    return fig


def demand_chart(hist: pd.DataFrame, f: pd.Series, target: float) -> go.Figure:
    """Son 30 hafta gerçek satış + 4 haftalık medyan tahmin + %90 ve %80 bant + sarı kesikli hedef stok çizgisi."""
    hist = hist.tail(CHART_WEEKS)
    last = pd.Timestamp(f["last_data_week"])
    wk = [last + pd.Timedelta(weeks=h) for h in range(1, 5)]
    q = {p: [float(f[f"forecast_w{h}_q{p:02d}"]) for h in range(1, 5)] for p in (5, 10, 50, 90, 95)}
    x_all = [last] + wk
    y_last = float(hist["qty"].iloc[-1])
    fig = go.Figure()
    fig.add_scatter(x=hist["week"], y=hist["qty"], name="Gerçek satış", line=dict(color=INK, width=2), mode="lines")
    fig.add_scatter(x=x_all, y=[y_last] + q[95], line=dict(width=0), mode="lines", showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=x_all,
        y=[y_last] + q[5],
        fill="tonexty",
        fillcolor="rgba(61,111,182,.14)",
        line=dict(width=0),
        mode="lines",
        name="%90 aralık (q05–q95)",
        hoverinfo="skip",
    )
    fig.add_scatter(x=x_all, y=[y_last] + q[90], line=dict(width=0), mode="lines", showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=x_all,
        y=[y_last] + q[10],
        fill="tonexty",
        fillcolor="rgba(61,111,182,.32)",
        line=dict(width=0),
        mode="lines",
        name="%80 aralık (q10–q90)",
        hoverinfo="skip",
    )
    fig.add_scatter(x=x_all, y=[y_last] + q[50], name="Tahmin (medyan)", line=dict(color=BLUE, width=2.5), mode="lines+markers")
    fig.add_hline(y=target, line=dict(color=YELLOW, width=2.5, dash="dash"))
    fig.add_annotation(
        x=hist["week"].iloc[0],
        y=target,
        text=f"Hedef stok {tr_int(target)}",
        showarrow=False,
        yshift=12,
        xanchor="left",
        font=dict(family=MONO, size=12, color=INK),
        bgcolor="rgba(251,252,253,.85)",
    )
    fig.add_shape(type="line", x0=last, x1=last, y0=0, y1=1, yref="paper", line=dict(color=INK, width=1, dash="dot"))
    fig.add_annotation(
        x=last,
        y=1,
        yref="paper",
        text="bugün",
        showarrow=False,
        xanchor="right",
        xshift=-4,
        yanchor="top",
        font=dict(family=MONO, size=12, color=INK),
    )
    return style_axes(fig, "Haftalık adet", 360, "%d.%m.%y")


def stock_chart(sim: pd.DataFrame, on_hand: float) -> go.Figure:
    """Monte Carlo stok yelpazesi: p10-p90 bandı, medyan çizgisi, ince kırmızı sıfır çizgisi."""
    x = ["Bugün"] + [f"{int(w)}. hafta sonu" for w in sim["week"]]
    p = {k: [on_hand] + sim[f"stock_p{k}"].tolist() for k in (10, 50, 90)}
    fig = go.Figure()
    fig.add_scatter(x=x, y=p[90], line=dict(width=0), mode="lines", showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=x,
        y=p[10],
        fill="tonexty",
        fillcolor="rgba(61,111,182,.32)",
        line=dict(width=0),
        mode="lines",
        name="%80 yelpaze (p10–p90)",
        hoverinfo="skip",
    )
    fig.add_scatter(x=x, y=p[50], name="Medyan stok", line=dict(color=BLUE, width=2.5), mode="lines+markers")
    fig.add_hline(y=0, line=dict(color=RED, width=1))
    fig.add_annotation(
        x=x[-1],
        y=0,
        text="stok bitti (0)",
        showarrow=False,
        yshift=-12,
        xanchor="right",
        font=dict(family=MONO, size=12, color=RED),
    )
    return style_axes(fig, "Eldeki stok (adet)", 300)


def tab_orders(data: dict, on_hand_map: dict, sl: int, lead: int, uploaded: bool) -> None:
    table = cached_order_table(tuple(sorted(on_hand_map.items())), sl, lead)
    n = int((table["Sipariş at"] > 0).sum())
    st.markdown(
        f"**{n} üründen sipariş verin** (%{sl} hizmet düzeyi, {lead} hafta tedarik). "
        + (
            "Eldeki stok olarak yüklediğiniz dosya kullanıldı."
            if uploaded
            else "Eldeki stok tüm ürünler için 0 varsayıldı; gerçek stoklar için `Veri yükle` sekmesini kullanın."
        )
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=420,
        column_config={
            "Hedef stok": st.column_config.NumberColumn(format="%d"),
            "Güvenlik stoku": st.column_config.NumberColumn(format="%d"),
            "Eldeki stok": st.column_config.NumberColumn(format="%d"),
            "Sipariş at": st.column_config.NumberColumn(format="%d", help="Hedef stok - eldeki stok"),
        },
    )
    st.download_button("Sipariş listesini indir", to_csv_bytes(table), "siparis_listesi.csv", "text/csv")


def merge_models(comp: pd.DataFrame | None, ml: pd.DataFrame | None) -> pd.DataFrame | None:
    """Kayıtlı test tablosu ile makine öğrenmesi karşılaştırmasını birleştirir (aynı model iki tabloda varsa ikincisi)."""
    if ml is None:
        return comp
    if comp is not None:
        ml = pd.concat([ml, comp[~comp["model"].isin(ml["model"])]], ignore_index=True)
    return ml.sort_values("MAE").reset_index(drop=True)


def model_chart(comp: pd.DataFrame) -> go.Figure:
    """Modellerin test MAE değerleri; makine öğrenmesi mavi, basit yöntemler gri."""
    d = comp.sort_values("MAE", ascending=False)
    fig = go.Figure()
    for is_ml, name, color in ((True, "Makine öğrenmesi", BLUE), (False, "Basit yöntem", "#9AA5B1")):
        g = d[d["model"].isin(ML_MODELS) == is_ml]
        fig.add_bar(
            y=g["model"].map(MODEL_NAMES).fillna(g["model"]), x=g["MAE"], orientation="h", name=name, marker_color=color,
            text=[f"{v:.1f}".replace(".", ",") for v in g["MAE"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: MAE %{text}<extra></extra>",
        )
    fig.update_layout(
        height=90 + 30 * len(d), margin=dict(l=10, r=50, t=40, b=10), paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        font=dict(color=INK, size=13), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), bargap=0.3,
        xaxis=dict(visible=False, range=[0, float(d["MAE"].max()) * 1.1]),
        yaxis=dict(categoryorder="array", categoryarray=list(d["model"].map(MODEL_NAMES).fillna(d["model"])), automargin=True),
    )
    return fig


def _round1(v: float) -> int:
    """Tek anlamlı basamağa yuvarlar (senaryo varsayılanları için): 272 -> 300."""
    return int(float(f"{max(v, 1.0):.0e}"))


def tab_scenarios(f: pd.Series, item: str, target: float, sl: int, lead: int) -> None:
    """Seçili ürün için stok tükenmesi ve stok fazlası senaryolarını yan yana hesaplar."""
    st.markdown(f"##### {item} · {html.escape(str(f['description']))}")
    st.caption(
        f"%{sl} hizmet düzeyi, {lead} hafta tedarik, hedef stok {tr_int(target)} adet. "
        "Stokları değiştirerek kendi senaryonuzu deneyebilirsiniz."
    )
    a, b = st.columns(2)
    low = a.number_input("Az stok (adet)", min_value=0, value=_round1(0.5 * float(f["forecast_w1"])), key=f"sc_low_{item}")
    high = b.number_input("Fazla stok (adet)", min_value=0, value=_round1(2.2 * target), key=f"sc_high_{item}_{sl}_{lead}")
    total4 = sum(float(f[f"forecast_w{h}"]) for h in range(1, 5))
    rows = []
    for name, stock, goal in (
        ("Az stok, sipariş verilmiyor", low, 0.0),
        ("Az stok, öneriye uyuluyor", low, target),
        ("Fazla stok, öneriye uyuluyor", high, target),
    ):
        sim = simulate_item(item, float(stock), goal, lead)
        end = float(sim["stock_p50"].iloc[-1])
        rows.append({
            "Senaryo": name,
            "Eldeki stok": tr_int(stock),
            "Sipariş": tr_int(max(0.0, goal - stock)),
            f"{lead}. haftada tükenme": tr_pct(float(sim["p_stockout"].iloc[lead - 1])),
            f"{lead + 1}.–4. haftada tükenme": tr_pct(float(sim["p_stockout_any"].iloc[0])),
            "4. hafta sonu stok (medyan)": tr_int(end),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        f"Ürünün 4 haftalık toplam tahmini {tr_int(total4)} adet. Sipariş {lead + 1}. haftanın başında geldiği için "
        "ondan önceki risk siparişle değişmez."
    )


def tab_model(data: dict, sl: int) -> None:
    comp, cost, quant = data["compare"], data["cost"], data["quantile"]
    st.markdown("##### Test dönemi: modellerin hatası")
    comp = merge_models(comp, data["ml"])
    if comp is not None:
        st.caption(
            "Düşük hata daha iyidir. MAE ve RMSE adet, MAPE ve WAPE yüzdedir. "
            "MASE: 1'in altı, geçen haftayı tekrarlamaktan iyi demektir. "
            "Bias: 1'in altı eksik tahmin demektir. MAPE, satışı sıfır olan haftaları içermez."
        )
        st.plotly_chart(model_chart(comp), width="stretch", config={"displayModeBar": False})
        cols = [c for c in ("MAE", "RMSE", "MAPE", "WAPE", "WAPE_4w", "Bias", "MASE") if c in comp.columns]
        t = comp[cols].rename(columns={"MAPE": "MAPE (%)", "WAPE": "WAPE (%)", "WAPE_4w": "WAPE, 4 hf toplam (%)"})
        t.insert(0, "Tür", ["Makine öğrenmesi" if m in ML_MODELS else "Basit yöntem" for m in comp["model"]])
        t.insert(0, "Model", comp["model"].map(MODEL_NAMES).fillna(comp["model"]))
        fmt = {k: "%.2f" if k in ("Bias", "MASE") else "%.1f" for k in t.columns[2:]}
        st.dataframe(
            t,
            hide_index=True,
            width="stretch",
            height=36 * (len(t) + 1),
            column_config={
                "Model": st.column_config.TextColumn(width="medium"),
                **{k: st.column_config.NumberColumn(format=v) for k, v in fmt.items()},
            },
        )
        if data["ml"] is None:
            st.info("Random Forest, XGBoost ve MAPE için terminalde `python -m src.ml_karsilastirma` çalıştırın.")
        else:
            st.caption(
                "Paneldeki model doğrulama dönemine göre seçildi; test sonucuna bakılarak değiştirilmedi. "
                "MAPE sütununda None: bu yöntem için hesaplanmadı."
            )
    st.markdown("##### Tahmin aralıkları gerçeği yakalıyor mu?")
    st.caption("Hedef: %80 aralık gerçeğin %80'ini, %90 aralık %90'ını içermeli.")
    if quant is not None:
        names = {"weekly": "Haftalık", "total_2w": "2 hafta toplam", "total_4w": "4 hafta toplam"}
        q = pd.DataFrame(
            {
                "Düzey": quant["level"].map(names).fillna(quant["level"]),
                "%80 aralık kapsama": quant["coverage_80"] * 100,
                "%90 aralık kapsama": quant["coverage_90"] * 100,
                "Pinball hata": quant["pinball"],
            }
        )
        st.dataframe(
            q,
            hide_index=True,
            width="stretch",
            column_config={
                "%80 aralık kapsama": st.column_config.NumberColumn(format="%.1f %%"),
                "%90 aralık kapsama": st.column_config.NumberColumn(format="%.1f %%"),
                "Pinball hata": st.column_config.NumberColumn(format="%.3f"),
            },
        )
    st.markdown(f"##### Stok maliyeti: %{sl} hizmet düzeyi")
    st.caption("Test dönemi, 100 ürün, 17 hafta. Maliyet: elde tutma + stoksuzluk (kayıp kâr), £.")
    if cost is not None:
        c = cost[(cost["service_level"] - sl / 100).abs() < 1e-6]
        scen = {"fixed": "Sabit 1 hafta", "random_1_2w": "Belirsiz 1–2 hafta"}
        t = pd.DataFrame(
            {
                "Tedarik süresi": c["lead_time_scenario"].map(scen),
                "Politika": c["policy"].map({"point_normal": "Nokta + normal", "quantile": "Kuantil"}),
                "Yöntem": c["method"],
                "Karşılama (%)": c["fill_rate"] * 100,
                "Stoksuz hafta": c["stockout_weeks"],
                "Ort. stok": c["avg_on_hand"],
                "Elde tutma (£)": c["holding_cost"],
                "Stoksuzluk (£)": c["stockout_cost"],
                "Toplam (£)": c["total_cost"],
            }
        )
        st.dataframe(
            t,
            hide_index=True,
            width="stretch",
            column_config={
                k: st.column_config.NumberColumn(format=f)
                for k, f in {
                    "Karşılama (%)": "%.1f",
                    "Stoksuz hafta": "%d",
                    "Ort. stok": "%.0f",
                    "Elde tutma (£)": "%.0f",
                    "Stoksuzluk (£)": "%.0f",
                    "Toplam (£)": "%.0f",
                }.items()
            },
        )
    cols = st.columns(2)
    figs = [x for x in FIGS if data["ml"] is None or x[0] != "model_karsilastirma.png"]  # eski grafikte yeni modeller yok
    for i, (fname, cap) in enumerate(figs):
        if (DATA_ROOT / "reports/figures" / fname).exists():
            cols[i % 2].image(str(DATA_ROOT / "reports/figures" / fname), caption=cap, width="stretch")


def tab_upload(data: dict, upload_file, errors: list[str], upload: dict | None) -> None:
    st.markdown("Eldeki stokları tek seferde yükleyin; sipariş listesi ve yan paneldeki stok buna göre güncellenir.")
    template = pd.DataFrame({"item_id": data["forecast"]["item_id"], "on_hand": 0})
    st.download_button("Stok şablonunu indir", to_csv_bytes(template), "stok_sablonu.csv", "text/csv")
    st.file_uploader("CSV yükle", type=["csv"], key="stok_csv", help="Sütunlar: item_id, on_hand")
    if upload_file is not None and errors:
        st.error("Dosya yüklenemedi. Aşağıdaki sorunları düzeltip yeniden yükleyin:\n\n" + "\n".join(f"- {e}" for e in errors))
    elif upload is not None:
        st.success(f"{len(upload)} ürünün eldeki stoku yüklendi. Listede olmayan ürünler için 0 varsayılır.")


def main() -> None:
    inject_css()
    if any(not (DATA_ROOT / p).exists() for p in FILES.values()):
        show_empty_state()
    data = load_data()
    inv = load_inventory_cfg()
    fc = data["forecast"]
    upload_file = st.session_state.get("stok_csv")
    upload, errors = validate_upload(upload_file.getvalue(), fc["item_id"]) if upload_file is not None else (None, [])
    sig = f"{upload_file.file_id}" if upload else "0"
    item, on_hand, sl, lead = sidebar(data, upload, sig, set(fc.columns))

    f = fc[fc["item_id"] == item].iloc[0]
    target, safety = targets(f, sl, lead, inv)
    qty = max(0.0, target - on_hand)
    sim = simulate_item(item, on_hand, target, lead)
    p_out = float(sim["p_stockout_any"].iloc[0])  # sipariş geldikten sonra herhangi bir haftada stoksuz kalma
    rho, rho_from_file = load_mc_rho()

    left, right = st.columns([5, 3], gap="medium")
    left.markdown(slip_html(item, str(f["description"]), qty, on_hand, target, sl, lead), unsafe_allow_html=True)
    right.markdown(
        fact_html(f"Hedef stok (%{sl})", tr_int(target), "adet", f"{lead + 1} haftalık talebi karşılar")
        + fact_html("Güvenlik stoku", tr_int(safety), "adet", "Medyan talebin üstüne eklenen pay")
        + fact_html(
            "Stoksuz kalma olasılığı",
            tr_pct(p_out),
            "",
            f"<b>{risk_label(p_out)}</b> · sipariş geldikten sonra ({lead + 1}.–4. hafta) en az bir hafta stoksuz kalma",
            risk=True,
        ),
        unsafe_allow_html=True,
    )

    hist = data["weekly"].query("item_id == @item").sort_values("week")
    st.markdown(
        '<div class="sec-title">Talep: geçmiş ve 4 haftalık tahmin</div>'
        f'<div class="sec-note">Son {CHART_WEEKS} hafta. Koyu mavi bant tahminin %80 aralığı (q10–q90), '
        "açık mavi bant %90 aralığıdır (q05–q95).</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(demand_chart(hist, f, target), width="stretch", config={"displayModeBar": False})
    st.markdown(
        '<div class="sec-title">Stok seyri: sonraki 4 hafta</div>'
        f'<div class="sec-note">Bu siparişi verirseniz ({tr_int(qty)} adet, {lead + 1}. haftanın başında gelir) '
        "stok bu bandın içinde kalır. Stoksuz kalma olasılığı: sipariş geldikten sonra, tahmin ufkunun sonuna (4. hafta) kadar "
        "en az bir haftada talebin eldeki stoku aşma olasılığıdır (2.000 simülasyon yolu; haftalar arası korelasyon "
        f"{rho:.2f}; yeni sipariş verilmediği varsayılır).</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(stock_chart(sim, on_hand), width="stretch", config={"displayModeBar": False})
    if not rho_from_file:
        st.caption("`results/mc_params.json` bulunamadı; haftalar arası korelasyon varsayılan 0,30 alındı (`make forecast`).")
    if lead == 1 and not has_quantile_targets(f, sl, lead):
        st.caption("Kuantil tabanlı hedef sütunları tahmin dosyasında yok; hedef stok normal yaklaşımla hesaplandı.")

    t1, t2, t4, t3 = st.tabs(["Sipariş listesi", "Model başarısı", "Senaryolar", "Veri yükle"])
    with t1:
        tab_orders(data, upload or {}, sl, lead, upload is not None)
    with t2:
        tab_model(data, sl)
    with t4:
        tab_scenarios(f, item, target, sl, lead)
    with t3:
        tab_upload(data, upload_file, errors, upload)


main()
