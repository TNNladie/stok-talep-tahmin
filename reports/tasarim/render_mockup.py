"""Depo Etiketi: stok karar destek panosunun statik arayüz taslağı (PNG + PDF).

Çalıştırma:  python3 reports/tasarim/render_mockup.py
Gerçek veriyi okur (weekly/items parquet, forecast_next_4w.csv); yeniden üretilebilir.
Yerleşim 1600x1000 birimdir; 3x süper-örnekleme ile çizilip 2400x1500 px'e (1.5x) indirgenir.
"""
import glob
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "tasarim"
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------- yazı tipleri
_fd = glob.glob("/root/.claude/skills/synced/*/canvas-design/canvas-fonts/")
FONT_DIR = Path(_fd[0])
FILES = {
    "disp": "BigShoulders-Bold.ttf",
    "sans": "InstrumentSans-Regular.ttf",
    "sansb": "InstrumentSans-Bold.ttf",
    "mono": "IBMPlexMono-Regular.ttf",
    "monob": "IBMPlexMono-Bold.ttf",
}

# ---------------------------------------------------------------- renkler (tasarım sistemi)
def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


PAGE = hexrgb("#E8EBEE")      # raf grisi
SIDE = hexrgb("#DDE2E7")      # yan panel (raf grisinden türetilmiş)
PAPER = hexrgb("#FBFCFD")     # kâğıt
NAVY = hexrgb("#16233A")      # lacivert mürekkep
BLUE = hexrgb("#3D6FB6")      # aralık mavisi
YEL = hexrgb("#F2B705")       # forklift sarısı (yalnızca sipariş)
RED = hexrgb("#C2412D")       # stoksuz kırmızısı (yalnızca risk)
LINE = hexrgb("#C5CCD4")      # çizgi grisi


def mix(a, b, t):
    return tuple(int(round(a[i] * t + b[i] * (1 - t))) for i in range(3))


MUTED = mix(NAVY, PAPER, 0.66)   # ikincil metin (lacivertin türevi)

W, H = 1600, 1000
S = 3  # süper-örnekleme
img = Image.new("RGB", (W * S, H * S), PAGE)
d = ImageDraw.Draw(img)
_fc = {}


def F(kind, size):
    k = (kind, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(str(FONT_DIR / FILES[kind]), int(round(size * S)))
    return _fc[k]


def P(v):
    return v * S


def tr_upper(s):
    return s.replace("i", "İ").replace("ı", "I").upper()


def tw(text, kind, size, track=0.0):
    f = F(kind, size)
    return (sum(f.getlength(c) for c in text) / S + track * size * max(len(text) - 1, 0)
            if track else f.getlength(text) / S)


def text(x, y, s, kind="sans", size=13, fill=NAVY, anchor="l", track=0.0):
    """y = taban çizgisi. anchor: l / r / m."""
    w = tw(s, kind, size, track)
    x0 = x if anchor == "l" else (x - w if anchor == "r" else x - w / 2)
    if not track:
        d.text((P(x0), P(y)), s, font=F(kind, size), fill=fill, anchor="ls")
        return w
    f = F(kind, size)
    cx = x0
    for c in s:
        d.text((P(cx), P(y)), c, font=f, fill=fill, anchor="ls")
        cx += f.getlength(c) / S + track * size
    return w


def ellipsize(s, kind, size, maxw):
    if tw(s, kind, size) <= maxw:
        return s
    while s and tw(s + "…", kind, size) > maxw:
        s = s[:-1]
    return s.rstrip() + "…"


def wrap(s, kind, size, maxw):
    lines, cur = [], ""
    for wd in s.split():
        t = (cur + " " + wd).strip()
        if tw(t, kind, size) <= maxw:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    lines.append(cur)
    return lines


def rrect(x0, y0, x1, y1, fill=None, outline=None, r=4, width=1):
    d.rounded_rectangle([P(x0), P(y0), P(x1), P(y1)], radius=P(r), fill=fill,
                        outline=outline, width=int(P(width)) if outline else 0)


def line(pts, fill, width=1.0):
    d.line([(P(x), P(y)) for x, y in pts], fill=fill, width=int(round(P(width))), joint="curve")


def dashed(x0, y0, x1, y1, fill, width=1.5, dash=6, gap=4):
    L = math.hypot(x1 - x0, y1 - y0)
    n = int(L // (dash + gap)) + 1
    for i in range(n):
        a = i * (dash + gap) / L
        b = min((i * (dash + gap) + dash) / L, 1)
        if a >= 1:
            break
        line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill, width)


def alpha_poly(pts, color, alpha):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).polygon([(P(x), P(y)) for x, y in pts], fill=color + (int(255 * alpha),))
    img.paste(Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"))


def dot(x, y, r, fill):
    d.ellipse([P(x - r), P(y - r), P(x + r), P(y + r)], fill=fill)


def card(x0, y0, x1, y1):
    rrect(x0, y0, x1, y1, fill=PAPER, outline=LINE)


def sec_title(x, y, s):
    """Bölüm başlığı: Big Shoulders, büyük harf, +2% aralık."""
    return text(x, y, tr_upper(s), "disp", 20, NAVY, track=0.02)


def trnum(v, nd=0):
    s = f"{v:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


# ---------------------------------------------------------------- veri
weekly = pd.read_parquet(ROOT / "data/processed/weekly.parquet")
items = pd.read_parquet(ROOT / "data/processed/items.parquet")
fc = pd.read_csv(ROOT / "results/forecast_next_4w.csv").set_index("item_id")

feat = items.sort_values("rank").iloc[0]
code, desc = str(feat["item_id"]), str(feat["description"])
fr = fc.loc[code]
ON_HAND, SL = 120, 95
hedef = float(fr["order_up_to_95"])
guvenlik = float(fr["safety_stock_95"])
siparis = int(round(max(0.0, hedef - ON_HAND)))

wk = weekly[weekly.item_id == code].sort_values("week")
hist = wk.tail(30)
data_first, data_last = weekly.week.min().date(), weekly.week.max().date()

qw = [{0.1: float(fr[f"forecast_w{k}_q10"]), 0.5: float(fr[f"forecast_w{k}_q50"]),
       0.9: float(fr[f"forecast_w{k}_q90"])} for k in range(1, 5)]

try:  # önce projenin kendi Monte Carlo simülasyonu
    from src.inventory.simulate import monte_carlo_stock, _inverse_cdf_sampler
    mc = monte_carlo_stock(qw, ON_HAND, hedef, n_sims=2000, seed=42, lead_time_weeks=1)
    KAYNAK = "monte_carlo_stock"
except Exception as e:  # yedek: aynı mantığın bağımsız kopyası
    KAYNAK = f"yedek simülasyon ({e})"
    def _inverse_cdf_sampler(qd):
        qs = np.array(sorted(qd)); vs = np.maximum.accumulate([qd[q] for q in qs])
        lo = max(0.0, vs[0] - (vs[1] - vs[0]) * qs[0] / (qs[1] - qs[0]))
        hi = vs[-1] + (vs[-1] - vs[-2]) / (qs[-1] - qs[-2]) * (1 - qs[-1])
        xp, fp = np.concatenate([[0], qs, [1]]), np.concatenate([[lo], vs, [hi]])
        return lambda u: np.interp(u, xp, fp)
    rng = np.random.default_rng(42); st = np.full(2000, float(ON_HAND)); rows = []
    for w_, q in enumerate(qw):
        if w_ == 1:
            st = st + max(0, hedef - ON_HAND)
        dm = _inverse_cdf_sampler(q)(rng.random(2000))
        rows.append({"week": w_ + 1, "p_stockout": float(np.mean(dm > st)),
                     **{f"stock_p{p}": float(np.percentile(np.maximum(st - dm, 0), p)) for p in (10, 50, 90)}})
        st = np.maximum(st - dm, 0)
    mc = pd.DataFrame(rows)
p_stockout = float(mc["p_stockout"].max())
print("stok simülasyonu kaynağı:", KAYNAK)
print(mc.round(3).to_string())

# en çok sipariş edilecek ilk 6 ürün (eldeki stok 0 varsayımıyla order_up_to_95)
top6 = fc.sort_values("order_up_to_95", ascending=False).head(6)

# ---------------------------------------------------------------- yan panel
SB = 280
d.rectangle([0, 0, P(SB), P(H)], fill=SIDE)
d.line([(P(SB), 0), (P(SB), P(H))], fill=LINE, width=P(1))
sx, sw = 32, SB - 64  # iç genişlik 216
text(sx, 72, "DEPO ETİKETİ", "disp", 32, NAVY, track=0.02)
text(sx, 96, "Stok talep tahmini · haftalık", "sans", 13, MUTED)
line([(sx, 116), (sx + sw, 116)], LINE, 1)


def label(y, s):
    text(sx, y, s, "sansb", 13, MUTED)


def box(y, h):
    rrect(sx, y, sx + sw, y + h, fill=PAPER, outline=LINE)


def chevron(cx, cy):
    line([(cx - 4, cy - 2), (cx, cy + 2), (cx + 4, cy - 2)], MUTED, 1.5)


# Ürün
label(152, "Ürün")
box(160, 56)
text(sx + 12, 182, code, "monob", 15, NAVY)
text(sx + 12, 202, ellipsize(desc, "sans", 13, sw - 12 - 36), "sans", 13, MUTED)
chevron(sx + sw - 18, 188)
# Eldeki stok
label(248, "Eldeki stok")
box(256, 40)
text(sx + 12, 281, str(ON_HAND), "monob", 15, NAVY)
text(sx + sw - 12, 281, "adet", "sans", 13, MUTED, anchor="r")
# Hizmet düzeyi (segmentli kontrol)
label(328, "Hizmet düzeyi")
box(336, 40)
segw = sw / 3
for i, v in enumerate((90, 95, 99)):
    x0 = sx + i * segw
    if v == SL:
        rrect(x0 + 3, 339, x0 + segw - 3, 373, fill=NAVY, r=3)
        text(x0 + segw / 2, 361, f"%{v}", "monob", 15, PAPER, anchor="m")
    else:
        text(x0 + segw / 2, 361, f"%{v}", "mono", 15, MUTED, anchor="m")
# Tedarik süresi
label(408, "Tedarik süresi")
box(416, 40)
text(sx + 12, 441, "1 hafta", "mono", 15, NAVY)
chevron(sx + sw - 18, 436)
# alt: veri aralığı
line([(sx, 904), (sx + sw, 904)], LINE, 1)
text(sx, 928, "Veri:", "mono", 12, MUTED)
text(sx, 948, f"{data_first} → {data_last}", "mono", 12, NAVY)

# ---------------------------------------------------------------- imza öğe: sipariş fişi
MX0, MX1 = SB + 40, W - 40   # ana alan 320..1560
cx0, cy0, cx1, cy1 = MX0, 40, MX0 + 736, 232
card(cx0, cy0, cx1, cy1)
# 45° tehlike şeridi (sol kenar, 28 px)
SW_ = 28
strip = Image.new("RGB", img.size, NAVY)
sd = ImageDraw.Draw(strip)
per, hgt = 24, cy1 - cy0
k = -hgt
while k < SW_ + per:
    a = cx0 + k
    sd.polygon([(P(a), P(cy1)), (P(a + per / 2), P(cy1)), (P(a + per / 2 + hgt), P(cy0)), (P(a + hgt), P(cy0))], fill=YEL)
    k += per
m = Image.new("L", img.size, 0)
md = ImageDraw.Draw(m)
md.rounded_rectangle([P(cx0), P(cy0), P(cx1), P(cy1)], radius=P(4), fill=255)
md.rectangle([P(cx0 + SW_), 0, img.size[0], img.size[1]], fill=0)
img.paste(strip, (0, 0), m)
d.line([(P(cx0 + SW_), P(cy0 + 1)), (P(cx0 + SW_), P(cy1 - 1))], fill=NAVY, width=P(1))
rrect(cx0, cy0, cx1, cy1, outline=LINE)
# kesik (perfore) üst kenar: yarım daireler
r_ = 4.5
x_ = cx0 + SW_ + 24
while x_ < cx1 - 20:
    d.ellipse([P(x_ - r_), P(cy0 - r_), P(x_ + r_), P(cy0 + r_)], fill=PAGE)
    d.arc([P(x_ - r_), P(cy0 - r_), P(x_ + r_), P(cy0 + r_)], 0, 180, fill=LINE, width=P(1))
    x_ += 20
# içerik
tx = cx0 + SW_ + 28
text(tx, cy0 + 48, code, "monob", 20, NAVY)
text(tx + tw(code, "monob", 20) + 14, cy0 + 48, desc, "sans", 15, NAVY)
text(tx, cy0 + 88, "BU HAFTA SİPARİŞ ET", "sansb", 13, MUTED, track=0.08)
numtxt = trnum(siparis)
nw = text(tx, cy0 + 160, numtxt, "disp", 64, NAVY, track=0.02)  # 64 birim = 96 px @1.5x
text(tx + nw + 12, cy0 + 160, "adet", "sansb", 20, NAVY)
# kopar çizgisi + hesap saplığı
tear = cx1 - 224
dashed(tear, cy0 + 20, tear, cy1 - 20, LINE, 1.5, 4, 4)
bx0, bx1 = tear + 24, cx1 - 24
text(bx0, cy0 + 48, "HESAP", "sansb", 13, MUTED, track=0.08)
for i, (a, b, col, bold) in enumerate((("Hedef stok", trnum(round(hedef)), NAVY, False),
                                        ("− Eldeki stok", trnum(ON_HAND), NAVY, False))):
    y = cy0 + 84 + i * 28
    text(bx0, y, a, "sans", 13, MUTED)
    text(bx1, y, b, "mono", 13, col, anchor="r")
line([(bx0, cy0 + 130), (bx1, cy0 + 130)], NAVY, 1)
text(bx0, cy0 + 154, "= Sipariş", "sansb", 13, NAVY)
text(bx1, cy0 + 154, numtxt, "monob", 15, NAVY, anchor="r")

# ---------------------------------------------------------------- üç olgu karosu
tx0 = cx1 + 16
tw_ = (MX1 - tx0 - 32) / 3
facts = [
    ("Hedef stok (%95)", trnum(round(hedef)), "adet", NAVY),
    ("Güvenlik stoku", trnum(round(guvenlik)), "adet", NAVY),
    ("Stoksuz kalma olasılığı", f"%{p_stockout * 100:.0f}".replace(".", ","), "en riskli hafta", RED),
]
for i, (lab, val, sub, col) in enumerate(facts):
    x0 = tx0 + i * (tw_ + 16)
    card(x0, 40, x0 + tw_, 232)
    for j, ln in enumerate(wrap(lab, "sansb", 13, tw_ - 32)):
        text(x0 + 16, 68 + j * 18, ln, "sansb", 13, NAVY)
    text(x0 + 16, 158, val, "disp", 32, col, track=0.02)
    text(x0 + 16, 190, sub, "mono", 12, MUTED)

# ---------------------------------------------------------------- talep grafiği
gx0, gy0, gx1, gy1 = MX0, 248, MX1, 628
card(gx0, gy0, gx1, gy1)
sec_title(gx0 + 24, gy0 + 38, "Haftalık talep ve 4 haftalık tahmin")
# gösterge (sağa yaslı)
leg = [("line", NAVY, "Gerçek satış"), ("line", BLUE, "Tahmin (medyan)"), ("band", 0.32, "%80 aralık"),
       ("band", 0.18, "%90 aralık"), ("dash", YEL, "Hedef stok")]
lx = gx1 - 24
for kind, col, lab in reversed(leg):
    w_ = tw(lab, "sans", 13)
    text(lx, gy0 + 34, lab, "sans", 13, NAVY, anchor="r")
    sx0 = lx - w_ - 8 - 20
    if kind == "line":
        line([(sx0, gy0 + 30), (sx0 + 20, gy0 + 30)], col, 2)
    elif kind == "dash":
        dashed(sx0, gy0 + 30, sx0 + 20, gy0 + 30, col, 2, 5, 3)
    else:
        alpha_poly([(sx0, gy0 + 24), (sx0 + 20, gy0 + 24), (sx0 + 20, gy0 + 36), (sx0, gy0 + 36)], BLUE, col)
    lx = sx0 - 24

px0, px1 = gx0 + 72, gx1 - 32
py0, py1 = gy0 + 84, gy1 - 44
YMAX = 3000
NH, NF = len(hist), 4
n = NH + NF
step = (px1 - px0 - 16) / (n - 1)
X = lambda i: px0 + 8 + i * step
Y = lambda v: py1 - (py1 - py0) * min(max(v, 0), YMAX) / YMAX
for t in range(0, YMAX + 1, 1000):
    line([(px0, Y(t)), (px1, Y(t))], LINE, 1)
    text(px0 - 12, Y(t) + 4, trnum(t), "mono", 12, MUTED, anchor="r")
text(px0, py0 - 14, "adet / hafta", "mono", 12, MUTED)
# bantlar
smp = [_inverse_cdf_sampler(q) for q in qw]
b80 = [(q[0.1], q[0.9]) for q in qw]
b90 = [(float(s(0.05)), float(s(0.95))) for s in smp]
xs = [X(NH - 1 + 1 + j) for j in range(NF)]
x_today = X(NH - 1)
for bands, a in ((b90, 0.18), (b80, 0.32)):
    up = [(xs[j], Y(bands[j][1])) for j in range(NF)]
    lo = [(xs[j], Y(bands[j][0])) for j in range(NF)]
    alpha_poly(up + lo[::-1], BLUE, a)
# hedef stok çizgisi
dashed(px0, Y(hedef), px1, Y(hedef), YEL, 2, 8, 5)
text(px1, Y(hedef) - 8, f"Hedef stok  {trnum(round(hedef))}", "monob", 12, NAVY, anchor="r")
# bugün ayırıcı
line([(x_today, py0 - 6), (x_today, py1)], MUTED, 1)
text(x_today, py0 - 12, "bugün", "mono", 12, NAVY, anchor="m")
# çizgiler
act = [(X(i), Y(v)) for i, v in enumerate(hist.qty.values)]
line(act, NAVY, 2)
fl = [(x_today, act[-1][1])] + [(xs[j], Y(qw[j][0.5])) for j in range(NF)]
line(fl, BLUE, 2)
dot(*act[-1], 3.5, NAVY)
for j in range(NF):
    dot(xs[j], Y(qw[j][0.5]), 3, BLUE)
# x ekseni etiketleri
line([(px0, py1), (px1, py1)], MUTED, 1)
dates = list(hist.week.dt.date)
for i in range(NH - 1, -1, -6):
    text(X(i), py1 + 22, str(dates[i]), "mono", 12, MUTED, anchor="m")
text(xs[-1], py1 + 22, "+4 hafta", "mono", 12, MUTED, anchor="m")

# ---------------------------------------------------------------- stok seyri (yelpaze)
sxa, sya, sxb, syb = MX0, 644, 760, 960
card(sxa, sya, sxb, syb)
sec_title(sxa + 24, sya + 38, "Stok seyri")
text(sxa + 24, sya + 60, "Sipariş sonrası beklenen stok · bant p10–p90", "sans", 13, MUTED)
qx0, qx1 = sxa + 64, sxb - 28
qy0, qy1 = sya + 100, syb - 44
p10 = [ON_HAND] + list(mc.stock_p10); p50 = [ON_HAND] + list(mc.stock_p50); p90 = [ON_HAND] + list(mc.stock_p90)
ymax = int(math.ceil(max(p90) / 500) * 500)
ymin = -0.07 * ymax
QX = lambda i: qx0 + 8 + i * (qx1 - qx0 - 16) / 4
QY = lambda v: qy1 - (qy1 - qy0) * (v - ymin) / (ymax - ymin)
for t in range(1000, ymax + 1, 1000):
    line([(qx0, QY(t)), (qx1, QY(t))], LINE, 1)
    text(qx0 - 10, QY(t) + 4, trnum(t), "mono", 12, MUTED, anchor="r")
up = [(QX(i), QY(p90[i])) for i in range(5)]
lo = [(QX(i), QY(p10[i])) for i in range(5)]
alpha_poly(up + lo[::-1], BLUE, 0.32)
line([(QX(i), QY(p50[i])) for i in range(5)], BLUE, 2)
for i in range(5):
    dot(QX(i), QY(p50[i]), 2.5, BLUE)
# sipariş gelir (sarı: sipariş eylemi)
dashed(QX(1), qy0 - 4, QX(1), qy1, YEL, 1.5, 4, 3)
text(QX(1) + 8, qy0 - 8, "sipariş gelir", "mono", 12, NAVY)
# sıfır çizgisi (kırmızı)
line([(qx0, QY(0)), (qx1, QY(0))], RED, 1)
text(qx0 - 10, QY(0) + 4, "0", "mono", 12, RED, anchor="r")
for i in range(5):
    text(QX(i), qy1 + 22 + 0, "bugün" if i == 0 else f"H{i}", "mono", 12, MUTED, anchor="m")
text(qx0, qy0 - 8, "adet", "mono", 12, MUTED)

# ---------------------------------------------------------------- sekmeler + sipariş listesi
tbx0, tby0, tbx1, tby1 = 776, 644, MX1, 960
card(tbx0, tby0 + 40, tbx1, tby1)
tabs = ["Sipariş listesi", "Model başarısı", "Veri yükle"]
x = tbx0
for i, t in enumerate(tabs):
    w_ = tw(t, "sansb" if i == 0 else "sans", 15) + 40
    if i == 0:
        rrect(x, tby0, x + w_, tby0 + 44, fill=PAPER, outline=LINE)
        d.rectangle([P(x + 1), P(tby0 + 40 - 0.5), P(x + w_ - 1), P(tby0 + 44 - 1)], fill=PAPER)
        text(x + 20, tby0 + 27, t, "sansb", 15, NAVY)
    else:
        text(x + 20, tby0 + 27, t, "sans", 15, MUTED)
    x += w_
# indir düğmesi
bt = "Sipariş listesini indir"
bw = tw(bt, "sansb", 13) + 32 + 28
bx0_ = tbx1 - bw
rrect(bx0_, tby0 + 4, tbx1, tby0 + 36, fill=NAVY, r=4)
text(bx0_ + 16, tby0 + 24, bt, "sansb", 13, PAPER)
ax = tbx1 - 26
line([(ax, tby0 + 14), (ax, tby0 + 25)], PAPER, 1.6)
line([(ax - 4, tby0 + 21), (ax, tby0 + 26), (ax + 4, tby0 + 21)], PAPER, 1.6)
line([(ax - 5, tby0 + 29), (ax + 5, tby0 + 29)], PAPER, 1.6)
# tablo
c_kod, c_urun = tbx0 + 24, tbx0 + 120
c_hed, c_sip = tbx1 - 24 - 120, tbx1 - 24
ty = tby0 + 40 + 16
text(c_kod, ty + 16, "Kod", "sansb", 13, MUTED)
text(c_urun, ty + 16, "Ürün", "sansb", 13, MUTED)
text(c_hed, ty + 16, "Hedef stok", "sansb", 13, MUTED, anchor="r")
text(c_sip, ty + 16, "Sipariş", "sansb", 13, MUTED, anchor="r")
line([(tbx0 + 24, ty + 26), (tbx1 - 24, ty + 26)], NAVY, 1)
for i, (iid, r) in enumerate(top6.iterrows()):
    y = ty + 26 + (i + 1) * 32
    text(c_kod, y - 12, str(iid), "mono", 13, NAVY)
    text(c_urun, y - 12, ellipsize(str(r["description"]), "sans", 13, c_hed - 90 - c_urun), "sans", 13, NAVY)
    v = int(round(r["order_up_to_95"]))
    text(c_hed, y - 12, trnum(v), "mono", 13, NAVY, anchor="r")
    text(c_sip, y - 12, trnum(v), "monob", 13, NAVY, anchor="r")
    if i < 5:
        line([(tbx0 + 24, y), (tbx1 - 24, y)], LINE, 1)
text(tbx0 + 24, tby1 - 12, "Eldeki stok 0 varsayımıyla, %95 hizmet düzeyi.", "sans", 12, MUTED)

# ---------------------------------------------------------------- kaydet
final = img.resize((2400, 1500), Image.LANCZOS)
final.save(OUT / "arayuz_tasarimi.png", optimize=True)
final.save(OUT / "arayuz_tasarimi.pdf", "PDF", resolution=150.0)
print("yazıldı:", OUT / "arayuz_tasarimi.png", "| sipariş", siparis, "| p_stockout", round(p_stockout, 3))
