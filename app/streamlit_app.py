"""Stok karar destek paneli (Türkçe): haftalık geçmiş, 4 haftalık tahmin ve sipariş önerisi.

Çalıştırma: streamlit run app/streamlit_app.py   (önce: make run, make forecast)
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402
from src.inventory.policy import recommend  # noqa: E402

FILES = {
    "weekly": ROOT / "data/processed/weekly.parquet",
    "items": ROOT / "data/processed/items.parquet",
    "forecast": ROOT / "results/forecast_next_4w.csv",
    "compare": ROOT / "results/model_comparison_test.csv",
    "stock": ROOT / "results/stok_simulasyonu.csv",
}
FIGS = [("model_karsilastirma.png", "Model karşılaştırması"), ("ufka_gore_hata.png", "Ufka göre hata"),
        ("stok_dengesi.png", "Stok dengesi"), ("tahmin_ornekleri.png", "Örnek tahminler")]

st.set_page_config(page_title="Stok Talep Tahmini", layout="wide")
st.title("Haftalık talep tahmini ve stok önerisi")
missing = [str(p.relative_to(ROOT)) for p in FILES.values() if not p.exists()]
if missing:
    st.error("Gerekli dosyalar bulunamadı: " + ", ".join(missing) + ". Önce terminalde `make run` ve `make forecast` çalıştırın.")
    st.stop()


@st.cache_data
def load():
    weekly = pd.read_parquet(FILES["weekly"])
    weekly["week"] = pd.to_datetime(weekly["week"])
    return (weekly, pd.read_parquet(FILES["items"]), pd.read_csv(FILES["forecast"]),
            pd.read_csv(FILES["compare"]), pd.read_csv(FILES["stock"]))


weekly, items, fc, comp, stock = load()
inv = load_config()["inventory"]
tab1, tab2 = st.tabs(["Ürün tahmini ve sipariş", "Model karşılaştırması"])

with tab1:
    labels = {r.item_id: f"{r.item_id} — {r.description}" for r in items.itertuples()}
    item = st.selectbox("Ürün", sorted(fc["item_id"]), format_func=lambda i: labels.get(i, i))
    f = fc[fc["item_id"] == item].iloc[0]
    hist = weekly[weekly["item_id"] == item].sort_values("week")
    last = pd.Timestamp(f["last_data_week"])
    weeks = [last + pd.Timedelta(weeks=h) for h in range(1, 5)]
    vals = [f[f"forecast_w{h}"] for h in range(1, 5)]
    fig = go.Figure()
    fig.add_scatter(x=hist["week"], y=hist["qty"], name="Gerçek (haftalık adet)", line=dict(color="#444444"))
    fig.add_scatter(x=[last] + weeks, y=[hist["qty"].iloc[-1]] + vals, name="Tahmin (4 hafta)",
                    line=dict(color="#0072B2", dash="dash"), mode="lines+markers")
    fig.update_layout(xaxis_title="Hafta", yaxis_title="Adet", height=380, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Sipariş önerisi")
    c1, c2, c3 = st.columns(3)
    on_hand = c1.number_input("Eldeki + yoldaki stok (adet)", min_value=0.0, value=0.0, step=10.0)
    sl = c2.slider("Hedef hizmet düzeyi", 0.80, 0.99, float(inv["service_level"]), 0.01)
    c3.metric("4 haftalık toplam tahmin", f"{sum(vals):,.0f}")
    r = recommend(pd.Series(vals).to_numpy(), f["residual_std_week"], on_hand,
                  inv["lead_time_days"], inv["review_period_days"], sl)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Güvenlik stoku", f"{r.safety_stock:,.0f}")
    m2.metric("Sipariş noktası", f"{r.reorder_point:,.0f}")
    m3.metric("Hedef stok düzeyi (S)", f"{r.order_up_to:,.0f}")
    m4.metric("Önerilen sipariş", f"{r.order_qty:,.0f}")
    st.caption(f"Tedarik süresi {inv['lead_time_days']} gün, gözden geçirme {inv['review_period_days']} gün. "
               "Güvenlik stoku doğrulama dönemi 1 hafta ilerisi tahmin hatasından hesaplanır.")

with tab2:
    st.subheader("Test dönemi: model karşılaştırması (düşük hata daha iyi)")
    st.dataframe(comp, hide_index=True)
    st.subheader("Stok simülasyonu (hizmet düzeyi x yöntem)")
    st.dataframe(stock, hide_index=True)
    for fname, title in FIGS:
        p = ROOT / "reports/figures" / fname
        if p.exists():
            st.image(str(p), caption=title)
