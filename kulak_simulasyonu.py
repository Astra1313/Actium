#!/usr/bin/env python3
"""
3D Kulak Simülasyonu (matplotlib + numpy)

Ses dalgasının yolculuğu:
  Kulak kepçesi -> Kulak kanalı -> Kulak zarı -> Kemikçikler (çekiç, örs, üzengi)
  -> Oval pencere -> Koklea (salyangoz) -> Frekansa göre uyarılan bölge

Kullanım:
  python kulak_simulasyonu.py              # etkileşimli pencere (kaydırıcılarla)
  python kulak_simulasyonu.py --save a.gif # GIF olarak kaydet

Gereksinim: pip install numpy matplotlib
Not: Ölçüler (mm) ve zaman ölçeği görselleştirme için yaklaşıktır, gerçek değildir.
"""
import argparse
import numpy as np
import matplotlib

parser = argparse.ArgumentParser()
parser.add_argument("--save", help="GIF dosya adı (verilirse pencere açılmaz)")
parser.add_argument("--freq", type=float, default=1000.0, help="Başlangıç frekansı (Hz)")
args = parser.parse_args()
if args.save:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

# ----------------------------------------------------------------- geometri
CANAL_R = 3.5          # kulak kanalı yarıçapı
CANAL_L = 25.0         # kanal uzunluğu (x: 0 -> 25)
DRUM_X = CANAL_L       # kulak zarı konumu
OVAL_X = 36.0          # oval pencere konumu
COCH_CENTER = np.array([42.0, 0.0, -6.0])
COCH_TURNS = 2.75
N_COCH = 220           # koklea üzerindeki nokta sayısı

s = np.linspace(0, 1, N_COCH)                  # 0 = taban (oval pencere), 1 = tepe
theta = s * COCH_TURNS * 2 * np.pi
coch_r = 7.0 * (1 - 0.72 * s)
# Spirali x-y düzleminde dönecek, z boyunca yükselecek şekilde kuruyoruz
coch_pts = np.column_stack([
    COCH_CENTER[0] + coch_r * np.cos(theta),
    COCH_CENTER[1] + coch_r * np.sin(theta),
    COCH_CENTER[2] + 12 * s,
])


def greenwood_peak(freq):
    """Frekansın koklea üzerinde en çok uyardığı konum (0=taban, 1=tepe)."""
    val = np.log10(freq / 165.4 + 0.88) / 2.1
    return float(np.clip(1 - val, 0.0, 1.0))


# ------------------------------------------------------------- şekil/eksen
fig = plt.figure(figsize=(11, 7))
ax = fig.add_axes([0.0, 0.12, 1.0, 0.80], projection="3d")
fig.text(0.5, 0.975, "3D Kulak Simülasyonu: ses dalgasının yolculuğu", ha="center", fontsize=13, weight="bold")
ax.set_xlim(-14, 52)
ax.set_ylim(-14, 14)
ax.set_zlim(-8, 16)
ax.set_box_aspect((66, 28, 24), zoom=1.25)
ax.set_axis_off()
ax.view_init(elev=22, azim=-62)

# Kulak kanalı (yarı saydam silindir)
phi = np.linspace(0, 2 * np.pi, 40)
xs = np.linspace(0, CANAL_L, 12)
X, P = np.meshgrid(xs, phi)
ax.plot_surface(X, CANAL_R * np.cos(P), CANAL_R * np.sin(P),
                color="#e0a899", alpha=0.18, linewidth=0, shade=False)
ax.plot_wireframe(X, CANAL_R * np.cos(P), CANAL_R * np.sin(P),
                  color="#b9776a", alpha=0.25, linewidth=0.4, rstride=4, cstride=1)

# Kulak kepçesi (huni)
xs2 = np.linspace(-9, 0, 10)
X2, P2 = np.meshgrid(xs2, phi)
R2 = CANAL_R + (0 - X2) ** 1.6 * 0.45
ax.plot_surface(X2, R2 * np.cos(P2), R2 * np.sin(P2),
                color="#f0b8a4", alpha=0.22, linewidth=0, shade=False)

# Orta kulak boşluğu (hafif balon)
u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
ax.plot_surface(30.5 + 7 * np.cos(u) * np.sin(v) * 0.9,
                5.5 * np.sin(u) * np.sin(v),
                4.5 * np.cos(v),
                color="#9ec9e8", alpha=0.07, linewidth=0, shade=False)

# Denge organı (yarım daire kanallar): üç dik halka, sadece dekor
tt = np.linspace(0, 2 * np.pi, 80)
c0 = np.array([38.0, 0.0, 17.0 - 6.0])
rr = 3.6
ax.plot(c0[0] + rr * np.cos(tt), c0[1] + rr * np.sin(tt), c0[2] + 0 * tt, color="#8fb996", alpha=0.6, lw=1.6)
ax.plot(c0[0] + rr * np.cos(tt), c0[1] + 0 * tt, c0[2] + rr * np.sin(tt), color="#8fb996", alpha=0.6, lw=1.6)
ax.plot(c0[0] + 0 * tt, c0[1] + rr * np.cos(tt), c0[2] + rr * np.sin(tt), color="#8fb996", alpha=0.6, lw=1.6)

# Koklea omurgası (statik)
ax.plot(coch_pts[:, 0], coch_pts[:, 1], coch_pts[:, 2],
        color="#6b5b95", alpha=0.18, lw=7, solid_capstyle="round")

# Etiketler
for txt, pos in [("Kulak kepçesi", (-9, 0, 10)),
                 ("Kulak kanalı", (12, 0, 7)),
                 ("Kulak zarı", (DRUM_X, 0, -6)),
                 ("Kemikçikler", (31, 0, 5.5)),
                 ("Koklea", (47, 0, 7)),
                 ("Denge organı", (38, 0, 14))]:
    ax.text(*pos, txt, fontsize=9, ha="center", color="#333")

# ------------------------------------------------ dinamik (animasyon) nesneleri
N_RINGS = 7
rings = [ax.plot([], [], [], color="#2b7de9", lw=1.6)[0] for _ in range(N_RINGS)]

# Kulak zarı: noktalardan oluşan disk
rd = np.sqrt(np.random.RandomState(1).rand(180)) * CANAL_R
ad = np.random.RandomState(2).rand(180) * 2 * np.pi
drum_y, drum_z = rd * np.cos(ad), rd * np.sin(ad)
drum_sc = ax.scatter(np.full_like(rd, DRUM_X), drum_y, drum_z,
                     c="#d9534f", s=8, depthshade=False)

# Kemikçikler: çekiç -> örs -> üzengi
ossicles, = ax.plot([], [], [], "-o", color="#555", lw=3, ms=6)

# Koklea noktaları
coch_sc = ax.scatter(coch_pts[:, 0], coch_pts[:, 1], coch_pts[:, 2],
                     c=np.zeros(N_COCH), cmap="coolwarm", vmin=-1, vmax=1,
                     s=10, depthshade=False)
peak_marker, = ax.plot([], [], [], "*", color="gold", ms=16, mec="k")

info = fig.text(0.5, 0.93, "", ha="center", fontsize=10)

# ------------------------------------------------------------- kaydırıcılar
ax_f = fig.add_axes([0.15, 0.09, 0.7, 0.025])
ax_a = fig.add_axes([0.15, 0.04, 0.7, 0.025])
sl_f = Slider(ax_f, "Frekans (log10 Hz)", np.log10(100), np.log10(10000),
              valinit=np.log10(args.freq))
sl_a = Slider(ax_a, "Ses şiddeti", 0.1, 1.0, valinit=0.7)


def freq_hz():
    return 10 ** sl_f.val


def update(frame):
    t = frame / 30.0                       # saniye
    f = freq_hz()
    amp = sl_a.val
    frac = (np.log10(f) - 2) / 2           # 0..1 (100 Hz..10 kHz)
    w = 2 * np.pi * (0.7 + 1.3 * frac)     # yavaş çekim görsel frekansı
    spacing = 34.0 / (1 + 3.0 * frac)      # dalga boyu (görsel)
    speed = 14.0

    # Dalga cepheleri: kepçeden zara doğru ilerleyen halkalar
    th = np.linspace(0, 2 * np.pi, 40)
    for i, ln in enumerate(rings):
        x = -14 + ((speed * t + i * spacing) % (DRUM_X + 14))
        if x < -9:                      # kepçenin dışı: geniş dalga cephesi
            r = 13.0 - 0.1 * (x + 14)
        elif x < 0:                     # kepçe içi: huni daralır
            r = CANAL_R + (0 - x) ** 1.6 * 0.45
        else:                           # kulak kanalı
            r = CANAL_R
        ln.set_data_3d(np.full_like(th, x), r * np.cos(th), r * np.sin(th))
        ln.set_alpha(0.25 + 0.6 * amp)

    # Kulak zarı titreşimi
    d = 1.6 * amp * np.sin(w * t)
    dx = DRUM_X + d * (1 - (rd / CANAL_R) ** 2)
    drum_sc._offsets3d = (dx, drum_y, drum_z)

    # Kemikçik zinciri
    ossicles.set_data_3d(
        [DRUM_X + d, 28.5 + d * 0.8, 32.0 + d * 0.65, OVAL_X + d * 0.45],
        [0, 0.5, 1.0, 0.0],
        [0, 1.8, 2.5, 0.0],
    )

    # Koklea: yürüyen dalga + frekansa özel tepe
    sp = greenwood_peak(f)
    env = np.exp(-((s - sp) / 0.11) ** 2)
    env = 0.12 + 0.88 * env
    phase = 2 * np.pi * 3.0 * s * (1 + 2 * (s / max(sp, 0.05)) ** 2 * 0.15)
    disp = amp * env * np.cos(w * t - phase)
    coch_sc.set_array(disp)
    coch_sc.set_sizes(10 + 55 * np.abs(disp) * env)

    # Tepe işaretçisi
    k = int(np.clip(sp * (N_COCH - 1), 0, N_COCH - 1))
    peak_marker.set_data_3d([coch_pts[k, 0]], [coch_pts[k, 1]], [coch_pts[k, 2] + 1.5])

    region = "tabana yakın (tiz sesler)" if sp < 0.33 else \
             "orta bölge" if sp < 0.66 else "tepeye yakın (pest sesler)"
    info.set_text(f"{f:7.0f} Hz  |  Koklea'da en çok uyarılan bölge: {region}")
    return rings + [drum_sc, ossicles, coch_sc, peak_marker, info]


anim = FuncAnimation(fig, update, frames=120, interval=33, blit=False)

if args.save:
    anim.save(args.save, writer="pillow", fps=20, dpi=70)
    print("Kaydedildi:", args.save)
else:
    plt.show()
