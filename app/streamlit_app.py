"""Stok karar destek ekranı.  Çalıştırma: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, load_config  # noqa: E402
from src.data.clean import ensure_is_open, make_demo_data, make_demo_lines  # noqa: E402
from src.evaluation.backtest import run_ml  # noqa: E402
from src.features.build import add_features  # noqa: E402
from src.inventory.policy import demand_column, recommend  # noqa: E402
from src.models.ml import FINAL_MODEL, TOTAL_MODEL  # noqa: E402
from src.models.train import fit_final, fit_total_final, load, load_lines, load_total, predict_future  # noqa: E402

st.set_page_config(page_title="Stok Talep Tahmini", layout="wide")
cfg = load_config()
H = cfg["forecast"]["horizon"]

st.title("Stok Talep Tahmin ve Sipariş Önerisi")
up = st.sidebar.file_uploader("Satış verisi (CSV: date,item_id,qty,price; is_open isteğe bağlı)", type="csv")
processed = ROOT / cfg["data"]["processed_path"]
lines = None                         # kalem tablosu (fatura satırları): stock çıktısı için; CSV yüklemesinde yoktur
if up is not None:
    daily = pd.read_csv(up, parse_dates=["date"])
elif processed.exists():
    daily = pd.read_parquet(processed)
    lines = load_lines(cfg)
else:
    daily = make_demo_data()
    lines = make_demo_lines(daily)
    st.sidebar.info("Demo verisi kullanılıyor.")
daily["item_id"] = daily["item_id"].astype(str)
daily = ensure_is_open(daily)        # CSV'de is_open yoksa satış takviminden türetilir

item = st.sidebar.selectbox("Ürün", sorted(daily["item_id"].unique()))
on_hand = st.sidebar.number_input("Eldeki stok (adet)", min_value=0, value=50)
L = st.sidebar.slider("Tedarik süresi (gün)", 1, 21, cfg["inventory"]["lead_time_days"])
sl = st.sidebar.slider("Hizmet düzeyi", 0.80, 0.99, cfg["inventory"]["service_level"])


@st.cache_data
def forecast_all(df: pd.DataFrame, lines: pd.DataFrame | None) -> tuple[pd.DataFrame, dict[str, float], str]:
    """Son tarihten sonraki H gün için üç çıktı: `pred` (günlük, ensemble), `pred_total` (önceki toplam çıktı) ve,
    kalem tablosu varsa, `pred_stock` (Tur 3 stok çıktısı; stok önerisi bunu kullanır) + ürün bazlı artık std (sigma_e).

    models/ensemble.pkl varsa ve aynı ürünlerle, aynı son tarihe kadar eğitildiyse o kullanılır;
    değilse (ör. yüklenen farklı bir CSV) model bu veriyle anında eğitilir."""
    model, meta = load(FINAL_MODEL)
    same = (meta is not None and meta["items"] == sorted(df["item_id"].unique().tolist())
            and meta["train_end"] == str(df["date"].max().date()))
    if same:
        tm = load_total()
        if tm is None or tm.cutoff != df["date"].max():
            tm = fit_total_final(df, cfg)
        fc = predict_future(model, df, cfg, meta["features"], tm, lines)
        stock_sig = meta.get("residual_std_stock") if lines is not None else None
        sig = stock_sig or meta.get("residual_std_total") or meta["residual_std"]
        return fc, sig, f"Kayıtlı model ({meta['trained_at']})"
    model, cols = fit_final(df, cfg, FINAL_MODEL)
    val = run_ml(add_features(df, cfg["forecast"]["lags"], cfg["forecast"]["rolling_windows"], H),
                 df["date"].max() - pd.Timedelta(days=H), H, cfg["models"], [TOTAL_MODEL],
                 cfg["forecast"].get("target_clip_quantile"), cfg)
    sig = (val["y"] - val["pred"]).groupby(val["item_id"]).std().fillna(0).to_dict()
    return predict_future(model, df, cfg, cols, fit_total_final(df, cfg), lines), sig, "Bu veriyle anında eğitildi"


fc, sigmas, source = forecast_all(daily, lines)
st.sidebar.caption(f"Model: {source}")
f_item = fc[fc["item_id"] == item].sort_values("date")
resid_std = float(sigmas.get(item, 0.0))
dcol = demand_column(f_item)       # stok önerisi stok çıktısını (pred_stock) kullanır; yoksa pred_total, o da yoksa günlük pred
rec = recommend(f_item[dcol].to_numpy(), resid_std, on_hand, L, cfg["inventory"]["review_period_days"], sl)

c1, c2, c3, c4 = st.columns(4)
c1.metric("28 gün tahmini talep", f"{f_item[dcol].sum():.0f}")
c2.metric("Güvenlik stoku", f"{rec.safety_stock:.0f}")
c3.metric("Yeniden sipariş noktası", f"{rec.reorder_point:.0f}")
c4.metric("Önerilen sipariş", f"{rec.order_qty:.0f}" if rec.should_order else "Gerek yok")

hist = daily[daily["item_id"] == item].tail(120)
fig = go.Figure()
fig.add_scatter(x=hist["date"], y=hist["qty"], name="Gerçek satış")
fig.add_scatter(x=f_item["date"], y=f_item["pred"], name="Tahmin (LightGBM + medyan)", line=dict(dash="dash"))
fig.update_layout(height=420, xaxis_title="Tarih", yaxis_title="Adet")
st.plotly_chart(fig, use_container_width=True)
st.caption("Üç çıktı: grafikteki çizgi günlük tahmindir (`pred`; günlük hatayı en aza indirir, toplamı düşük tahmin eder). "
           "`pred_total` önceki toplam çıktıdır (karşılaştırma için). Stok önerisi, talebi baz + toptan olarak ayıran "
           f"stok çıktısından (`pred_stock`) hesaplanır; şu an kullanılan sütun: `{dcol}`.")
if rec.should_order:
    st.success(f"Eldeki stok ({on_hand}) yeniden sipariş noktasının ({rec.reorder_point:.0f}) altında: "
               f"**{rec.order_qty:.0f} adet sipariş verin.**")
else:
    st.info("Stok yeterli; bu gözden geçirmede sipariş gerekmiyor.")
