#!/usr/bin/env python3
"""
Anatomik oranlı 3D kulak simülasyonu (SOL kulak, mm cinsinden)

Koordinatlar:  x = lateral(-) -> medial(+)   y = arka(-) -> ön(+)   z = aşağı(-) -> yukarı(+)
Yol: kepçe -> S şeklindeki dış kulak yolu -> eğik/konik kulak zarı -> malleus-incus-stapes
     -> oval pencere -> vestibül -> koklea (2.75 tur, ~34 mm) -> frekansa özgü uyarılma

Kullanım:
  python kulak_anatomik.py                 # etkileşimli pencere
  python kulak_anatomik.py --save a.gif    # GIF kaydet
  python kulak_anatomik.py --freq 4000

Gereksinim: pip install numpy matplotlib

NOT: Boyutlar yayınlanmış ortalama yetişkin değerlerine dayanır (kanal ~25 mm, zar ~10x9 mm,
     malleus ~8 mm, incus ~7 mm, stapes ~3.3 mm, taban plağı ~3x1.4 mm, koklea tabanı ~9 mm).
     Şekiller parametrik/şematiktir; hasta BT/MR'ından çıkarılmış gerçek mesh değildir.
"""
import argparse
import numpy as np
import matplotlib

ap = argparse.ArgumentParser()
ap.add_argument("--save", help="GIF dosya adı (pencere açılmaz)")
ap.add_argument("--freq", type=float, default=1000.0, help="Başlangıç frekansı (Hz)")
ap.add_argument("--azim", type=float, default=None)
ap.add_argument("--elev", type=float, default=None)
ap.add_argument("--view", choices=["full", "close"], default="close",
                help="full: tüm kulak, close: orta+iç kulak yakın plan")
args = ap.parse_args()
if args.save:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, CheckButtons, RadioButtons


# ------------------------------------------------------------------ yardımcılar
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def proj_perp(v, n):
    """v'nin n'e dik bileşeni."""
    return v - np.dot(v, n) * n


def tube(center, ra, rb, up=(0, 0, 1), nphi=28):
    """Merkez eğrisi etrafında eliptik kesitli tüp yüzeyi. ra: 'up' yönü, rb: yan yön."""
    T = np.gradient(center, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.cross(T, up)
    N /= np.linalg.norm(N, axis=1)[:, None]
    B = np.cross(T, N)
    phi = np.linspace(0, 2 * np.pi, nphi)[:, None]
    P = (center[None] + rb[None, :, None] * np.cos(phi)[:, :, None] * N[None]
         + ra[None, :, None] * np.sin(phi)[:, :, None] * B[None])
    return P[..., 0], P[..., 1], P[..., 2], T, N, B


def ellipsoid(c, axes, radii, n=22):
    u, v = np.mgrid[0:2 * np.pi:complex(n), 0:np.pi:complex(n // 2 + 1)]
    P = (np.asarray(c)[:, None, None]
         + radii[0] * np.cos(u) * np.sin(v) * axes[0][:, None, None]
         + radii[1] * np.sin(u) * np.sin(v) * axes[1][:, None, None]
         + radii[2] * np.cos(v) * axes[2][:, None, None])
    return P[0], P[1], P[2]


def rotate(points, origin, axis, theta):
    """Rodrigues dönüşü (axis birim vektör)."""
    p = np.atleast_2d(points) - origin
    c, s = np.cos(theta), np.sin(theta)
    out = p * c + np.cross(axis, p) * s + np.outer(p @ axis, axis) * (1 - c)
    return out + origin


# =================================================================== DIŞ KULAK YOLU
CANAL_L = 25.0
u = np.linspace(0, 1, 70)
S_CURVE = np.sin(np.pi * u) * np.sin(2 * np.pi * u)          # uçlarda teğet düz, ortada S
CL = np.column_stack([CANAL_L * u,
                      5.0 * u + 2.4 * S_CURVE,                # öne ve S kıvrımı
                      -3.0 * u + 2.0 * S_CURVE])              # hafif aşağı ve S kıvrımı
isthmus = np.exp(-((u - 0.65) / 0.14) ** 2)                   # ~2/3'te daralma (istmus)
RA = 4.5 - 1.3 * isthmus + 0.5 * u ** 3                       # yarı yükseklik
RB = 3.2 - 0.7 * isthmus + 1.2 * u ** 3                       # yarı genişlik
CART_END = int(0.34 * (len(u) - 1))                           # dış 1/3 kıkırdak, iç 2/3 kemik

# =================================================================== KULAK ZARI
D = CL[-1]
T_END = unit(CL[-1] - CL[-3])
# Zar kanal eksenine ~35° eğik (yer ile ~55°): ön-alt kenar daha medialde
N_M = unit(np.cos(np.radians(35)) * T_END + np.sin(np.radians(35)) * unit((0, -0.8, 0.6)))
W = np.array([0, 0.55, -0.83])
E1 = unit(proj_perp(W, N_M))           # zarın uzun ekseni (arka-üst -> ön-alt)
E2 = np.cross(N_M, E1)
U_P = unit(proj_perp(np.array([0, 0.15, 1.0]), N_M))   # zar düzleminde "yukarı"
DRUM_A, DRUM_B = 5.0, 4.4              # yarı eksenler -> ~10 x 8.8 mm
UMBO_DEPTH = 1.6                       # konik zarın umbo çukurluğu (medial)

# =================================================================== KEMİKÇİKLER
# Zar düzlemine göre: D + a*U_P + c*N_M
def at(a=0.0, c=0.0, extra=(0, 0, 0)):
    return D + a * U_P + c * N_M + np.asarray(extra, float)

UMBO = at(0, UMBO_DEPTH)
t_h = np.linspace(0, 4.6, 8)
HANDLE = np.array([at(t, 0.35 + UMBO_DEPTH * (1 - t / 4.8)) for t in t_h])   # manubrium (zara yapışık)
S_PROC = HANDLE[-1]                                    # lateral (kısa) çıkıntı
M_NECK = at(6.0, 2.2)
M_HEAD = at(7.4, 3.4)                                  # epitimpanum (attik) içinde
I_BODY = M_HEAD + 1.6 * N_M + np.array([0, -1.4, 0.3])
I_SHORT = I_BODY + np.array([0, -3.2, 0.6]) + 0.5 * N_M
I_LONG_TIP = at(0.8, 3.7, (0, -0.5, 0))
LENT = I_LONG_TIP + 0.9 * N_M                          # lentiküler çıkıntı
N_ST = unit(N_M + np.array([0, -0.2, 0.2]))            # stapes ekseni -> oval pencere
ST_HEAD = LENT + 0.4 * N_ST
FP_C = ST_HEAD + 2.7 * N_ST                            # taban plağı merkezi (3.3 mm stapes)
FP_E1 = unit(proj_perp(np.array([0, 1, 0.25]), N_ST))
FP_E2 = np.cross(N_ST, FP_E1)
tt = np.linspace(0, 2 * np.pi, 40)
FOOTPLATE = FP_C + 1.5 * np.outer(np.cos(tt), FP_E1) + 0.7 * np.outer(np.sin(tt), FP_E2)  # 3.0 x 1.4 mm
CRURA = [np.array([ST_HEAD, FP_C + 1.2 * FP_E1]), np.array([ST_HEAD, FP_C - 1.2 * FP_E1])]

# Ossiküler zincir dönme ekseni: ant. malleus bağı -> incus kısa çıkıntısı
AX_P = M_HEAD + np.array([0, 2.0, 0])
AX_D = unit(I_SHORT - AX_P)
_lever = np.linalg.norm(proj_perp(UMBO - AX_P, AX_D))   # umbo kaldıraç kolu
if np.dot(rotate(UMBO, AX_P, AX_D, 0.01)[0] - UMBO, N_M) < 0:
    AX_D = -AX_D                                          # +θ -> umbo medial

MALLEUS_PTS = {"handle": HANDLE, "neck": np.array([S_PROC, M_NECK, M_HEAD]),
               "head": M_HEAD[None], "sproc": S_PROC[None]}
INCUS_PTS = {"body": I_BODY[None], "short": np.array([I_BODY, I_SHORT]),
             "long": np.array([I_BODY, I_LONG_TIP, LENT]), "lent": LENT[None]}

# =================================================================== İÇ KULAK
VEST = FP_C + 2.4 * N_ST                               # vestibül merkezi (oval pencerenin medialinde)

# --- Koklea: log-spiral, 2.75 tur, taban ~9 mm, yükseklik ~5 mm
M_AX = unit((-0.35, 0.80, -0.35))                      # apeks: öne, laterale, aşağıya
E_R0 = unit(proj_perp(-N_ST, M_AX))                    # merkezden vestibüle doğru
E_T0 = np.cross(M_AX, E_R0)
N_COCH = 220
TH_MAX = 2.75 * 2 * np.pi
sc = np.linspace(0, 1, N_COCH)                         # 0 = taban, 1 = apeks
th = sc * TH_MAX
R0 = 3.6
r_c = R0 * np.exp(-0.092 * th)
C0 = VEST - R0 * E_R0 + 0.2 * M_AX
COCH = (C0 + (r_c * np.cos(th))[:, None] * E_R0 + (r_c * np.sin(th))[:, None] * E_T0
        + (4.4 * sc)[:, None] * M_AX)
COCH_RAD = 1.0 - 0.55 * sc

# --- Yarım daire kanallar (üç dik düzlem, ~270° yay, ~6.5 mm çap)
n1 = unit((0, 0.5, -0.866))                            # lateral kanal (öne 30° yukarı eğik)
v = np.array([0.7, 0.7, 0.0])
n2 = unit(proj_perp(v, n1))                            # superior kanal
n3 = np.cross(n1, n2)                                  # posterior kanal
SCC = []
for nrm, pref in [(n1, (0, -1, 0)), (n2, (0, 0, 1)), (n3, (0, -0.7, -0.3))]:
    d_i = unit(proj_perp(np.array(pref, float), nrm))
    q = np.cross(nrm, d_i)
    Rr = 3.2
    Cc = VEST + Rr * d_i
    a = np.linspace(0, 1.5 * np.pi, 60)
    arc = Cc + Rr * (np.outer(-np.cos(a), d_i) + np.outer(np.sin(a), q))
    SCC.append(arc)

# --- Östaki borusu (orta kulaktan nazofarenkse)
ET_START = at(0, 4.5, (0, 2.0, -3.5))
ET_DIR = unit((0.55, 0.65, -0.35))
ET_CL = ET_START + np.outer(np.linspace(0, 17, 30), ET_DIR)
ET_R = np.linspace(0.7, 1.4, 30)

# --- Koklear sinir (VIII. sinirin koklear dalı)
NERVE = C0 + np.outer(np.linspace(0, 11, 12), unit(N_ST + np.array([0, -0.4, 0.1])))

# --- Yuvarlak pencere (oval pencerenin altı-arkası, koklea tabanında)
ROUND_C = COCH[0] + np.array([0.0, -1.8, -1.9])


def greenwood_peak(freq):
    """Frekansın kokleada en çok uyardığı konum (0 = taban, 1 = apeks)."""
    return float(np.clip(1 - np.log10(freq / 165.4 + 0.88) / 2.1, 0, 1))


# =================================================================== KEPÇE (yüzey)
def pinna_surface():
    ys = np.linspace(-27, 9, 90)
    zs = np.linspace(-26, 39, 130)
    Y, Z = np.meshgrid(ys, zs)
    yc, zc, ry, rz = -9.0, 7.5, 18.0, 32.0
    w = 1 - 0.40 * np.clip((zc - 6 - Z) / 33.0, 0, 1)            # lobül altta daralır
    r = np.sqrt(((Y - yc) / (ry * w)) ** 2 + ((Z - zc) / rz) ** 2)

    d_c = np.sqrt(Y ** 2 + (Z / 1.25) ** 2)                      # meatustan uzaklık
    bowl = 3.5 * (1 - np.exp(-(d_c / 10) ** 2))                  # konka çukuru
    helix = 7.5 * np.exp(-((r - 0.86) / 0.09) ** 2)              # heliks
    d_ah = np.sqrt(Y ** 2 + ((Z - 3) / 1.1) ** 2)
    anti = 5.0 * np.exp(-((d_ah - 12.5) / 2.6) ** 2) / (1 + np.exp(Y / 2.0))   # antiheliks
    tragus = 6.5 * np.exp(-(((Y - 4.5) / 2.6) ** 2 + ((Z - 2.5) / 3.2) ** 2))
    antitragus = 4.5 * np.exp(-(((Y + 2.5) / 2.3) ** 2 + ((Z + 8) / 2.5) ** 2))
    lobule = 2.5 * np.exp(-(((Y + 2) / 6) ** 2 + ((Z + 19) / 5) ** 2))
    h = 2.0 + bowl + helix + anti + tragus + antitragus + lobule
    h *= np.clip(1 - (r - 0.92) / 0.10, 0, 1)                    # kenarda kafaya katlan
    X = -(h - 2.0)
    mask = (r > 1.02) | ((Y / 4.5) ** 2 + (Z / 5.2) ** 2 < 1.0)  # dış + kanal girişi deliği
    X = np.where(mask, np.nan, X)
    return X, Y, Z


# =================================================================== SAHNE
fig = plt.figure(figsize=(12, 7.4))
ax = fig.add_axes([0.0, 0.14, 1.0, 0.80], projection="3d")
fig.text(0.5, 0.975, "Anatomik 3D Kulak Simülasyonu (sol kulak)", ha="center",
         fontsize=13, weight="bold")
ax.set_axis_off()

VIEWS = {
    "Tüm kulak": dict(xl=(-30, 50), yl=(-27, 27), zl=(-26, 38), asp=(80, 54, 64), zoom=1.3,
                      elev=10, azim=172),
    "Orta+iç kulak": dict(xl=(20, 46), yl=(-8, 20), zl=(-12, 12), asp=(26, 28, 24), zoom=1.45,
                          elev=25, azim=160),
}

layers = {"Kepçe": [], "Dış kulak yolu": [], "Orta kulak boşluğu/Östaki": [],
          "Etiketler": [], "Sinyal halkaları": []}
pinna_labels = []
current_view = ["Orta+iç kulak" if args.view == "close" else "Tüm kulak"]

# Kepçe (gradyan tabanlı gölgelendirme ile kıvrımlar belli olsun)
PX, PY, PZ = pinna_surface()
_dXdz, _dXdy = np.gradient(np.nan_to_num(PX), PZ[:, 0], PY[0, :])
_nrm = np.stack([-np.ones_like(PX), _dXdy, _dXdz], -1)
_nrm /= np.linalg.norm(_nrm, axis=-1, keepdims=True)
_light = unit((-0.6, 0.35, 0.7))
_int = np.clip(_nrm @ _light, 0, 1) * 0.7 + 0.3
_fc = np.ones(PX.shape + (4,))
_fc[..., :3] = np.array([0.93, 0.72, 0.63]) * _int[..., None]
_fc[..., 3] = 0.6
layers["Kepçe"].append(ax.plot_surface(PX, PY, PZ, facecolors=_fc, shade=False,
                                       linewidth=0, edgecolor="none", antialiased=True))

# Dış kulak yolu: kıkırdak (pembe) + kemik (bej)
for (a0, a1, col) in [(0, CART_END + 1, "#e29f8d"), (CART_END, len(u), "#d9c9a3")]:
    X, Y, Z, *_ = tube(CL[a0:a1], RA[a0:a1], RB[a0:a1])
    layers["Dış kulak yolu"].append(
        ax.plot_surface(X, Y, Z, color=col, alpha=0.20, linewidth=0, shade=True))

# Orta kulak boşluğu (timpanik kavite) + Östaki borusu
mc = at(2.0, 3.5)
ex, ey, ez = ellipsoid(mc, [N_M, unit(np.cross(N_M, U_P)), U_P], (3.3, 5.5, 8.5))
layers["Orta kulak boşluğu/Östaki"].append(
    ax.plot_surface(ex, ey, ez, color="#9ec9e8", alpha=0.06, linewidth=0))
X, Y, Z, *_ = tube(ET_CL, ET_R, ET_R, up=(0, 0, 1), nphi=16)
layers["Orta kulak boşluğu/Östaki"].append(
    ax.plot_surface(X, Y, Z, color="#7fb7d9", alpha=0.35, linewidth=0))

# Vestibül
vx, vy, vz = ellipsoid(VEST, [np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])],
                       (2.4, 2.2, 2.0))
ax.plot_surface(vx, vy, vz, color="#8fb996", alpha=0.25, linewidth=0)

# Yarım daire kanallar
for arc in SCC:
    ax.plot(arc[:, 0], arc[:, 1], arc[:, 2], color="#5aa06a", lw=3.2, alpha=0.8,
            solid_capstyle="round")
    ax.plot(*arc[0:1].T, "o", color="#5aa06a", ms=7, alpha=0.9)        # ampulla

# Koklea tüpü (statik) + koklear sinir
cx_, cy_, cz_, *_ = tube(COCH, COCH_RAD, COCH_RAD, up=M_AX, nphi=14)
ax.plot_surface(cx_, cy_, cz_, color="#b39ddb", alpha=0.22, linewidth=0, shade=True)
ax.plot(NERVE[:, 0], NERVE[:, 1], NERVE[:, 2], color="#e6b422", lw=3, alpha=0.9)

# Oval ve yuvarlak pencere halkaları
ax.plot(FOOTPLATE[:, 0], FOOTPLATE[:, 1], FOOTPLATE[:, 2], color="#999", lw=1.0, ls="--")
rw = ROUND_C + 0.9 * np.outer(np.cos(tt), FP_E1) + 0.9 * np.outer(np.sin(tt), FP_E2)
ax.plot(rw[:, 0], rw[:, 1], rw[:, 2], color="#4a90d9", lw=1.6)

# Kulak zarı: fibröz halka (statik)
ring = D + DRUM_A * np.outer(np.cos(tt), E1) + DRUM_B * np.outer(np.sin(tt), E2)
ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], color="#a33", lw=1.5)

# ----------------------------------------------------------- dinamik nesneler
N_RINGS = 8
ring_lines = [ax.plot([], [], [], color="#2b7de9", lw=1.6)[0] for _ in range(N_RINGS)]
layers["Sinyal halkaları"] = ring_lines

rs = np.random.RandomState(3)
rho_g = np.concatenate([[0.0]] + [np.full(int(10 * k), k / 9.0) for k in range(1, 10)])
phi_g = np.concatenate([[0.0]] + [np.linspace(0, 2 * np.pi, int(10 * k), endpoint=False) + 0.3 * k
                                  for k in range(1, 10)])
DRUM_STATIC = (D + (DRUM_A * rho_g * np.cos(phi_g))[:, None] * E1
               + (DRUM_B * rho_g * np.sin(phi_g))[:, None] * E2
               + (UMBO_DEPTH * (1 - rho_g))[:, None] * N_M)
drum_sc = ax.scatter(*DRUM_STATIC.T, c="#d9534f", s=9, depthshade=False, alpha=0.9)

l_handle, = ax.plot([], [], [], "-", color="#3b3b3b", lw=3.2)
l_mneck, = ax.plot([], [], [], "-", color="#3b3b3b", lw=3.2)
p_mhead, = ax.plot([], [], [], "o", color="#3b3b3b", ms=9)
p_sproc, = ax.plot([], [], [], "o", color="#3b3b3b", ms=4)
p_ibody, = ax.plot([], [], [], "o", color="#7a4b2a", ms=9)
l_ishort, = ax.plot([], [], [], "-", color="#7a4b2a", lw=3)
l_ilong, = ax.plot([], [], [], "-", color="#7a4b2a", lw=2.4)
p_lent, = ax.plot([], [], [], "o", color="#7a4b2a", ms=4)
p_sthead, = ax.plot([], [], [], "o", color="#1f6f6f", ms=5)
l_crura = [ax.plot([], [], [], "-", color="#1f6f6f", lw=2)[0] for _ in range(2)]
l_foot, = ax.plot([], [], [], "-", color="#1f6f6f", lw=3.5)

coch_sc = ax.scatter(*COCH.T, c=np.zeros(N_COCH), cmap="coolwarm", vmin=-1, vmax=1,
                     s=10, depthshade=False)
peak_marker, = ax.plot([], [], [], "*", color="gold", ms=17, mec="k")

# ----------------------------------------------------------- etiketler
# Etiketler ekran koordinatında (noktasal ofsetle) yerleştirilir: döndürünce okunaklı kalır.
from mpl_toolkits.mplot3d import proj3d

_labels = []


deep_labels = []


def label(text, pos, off=(0, 0), pinna=False, deep=False):
    tx = ax.annotate(text, xy=(0, 0), xycoords="data", xytext=off, textcoords="offset points",
                     fontsize=7.5, color="#222", ha="center", va="center", zorder=50,
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65),
                     arrowprops=dict(arrowstyle="-", color="#777", lw=0.6, shrinkA=0, shrinkB=0))
    _labels.append((tx, np.asarray(pos, float)))
    layers["Etiketler"].append(tx)
    if pinna:
        pinna_labels.append(tx)
    if deep:
        deep_labels.append(tx)


def update_labels():
    proj = ax.get_proj()
    for tx, pos in _labels:
        x2, y2, _ = proj3d.proj_transform(pos[0], pos[1], pos[2], proj)
        tx.xy = (x2, y2)


label("Kulak kepçesi (aurikula)", (-8, -10, 37), (0, 8), pinna=True)
label("Tragus", (-3, 8, 8), (-30, 6), pinna=True)
label("Konka", (-4, -2, -2), (0, -22), pinna=True)
label("Dış kulak yolu (~25 mm)", CL[int(0.45 * len(u))], (10, -38))
label("Kulak zarı\n(membrana tympani)", D, (5, -42))
label("Malleus", M_HEAD, (-34, 14), deep=True)
label("İnkus", I_BODY, (40, 22), deep=True)
label("Stapes", FP_C, (-46, -4), deep=True)
label("Vestibül", VEST, (46, -16), deep=True)
label("Yarım daire kanallar", SCC[1][30], (48, 26), deep=True)
label("Koklea", COCH[N_COCH // 2], (-44, 10), deep=True)
label("Koklear sinir", NERVE[-1], (0, 12), deep=True)
label("Östaki borusu", ET_CL[-8], (0, -14), deep=True)
label("Yuvarlak pencere", ROUND_C, (-34, -34), deep=True)

info = fig.text(0.5, 0.935, "", ha="center", fontsize=10)
fig.text(0.985, 0.10, "Orta kulak kazancı ≈ zar/taban plağı alanı (~55/3.2 mm² ≈ 17×)\n"
         "× kemikçik kaldıracı (≈1.3) ≈ 22× basınç artışı",
         ha="right", fontsize=8, color="#444")

# ----------------------------------------------------------- kontroller
ax_f = fig.add_axes([0.42, 0.075, 0.38, 0.025])
ax_a = fig.add_axes([0.42, 0.035, 0.38, 0.025])
sl_f = Slider(ax_f, "Frekans", np.log10(100), np.log10(10000), valinit=np.log10(args.freq))
sl_a = Slider(ax_a, "Ses şiddeti", 0.1, 1.0, valinit=0.7)

names = list(layers)
ax_c = fig.add_axes([0.005, 0.01, 0.16, 0.14], frameon=False)
chk = CheckButtons(ax_c, names, [True] * len(names))
ax_r = fig.add_axes([0.20, 0.03, 0.14, 0.08], frameon=False)
rad = RadioButtons(ax_r, list(VIEWS), active=list(VIEWS).index(current_view[0]))
for tx in list(chk.labels) + list(rad.labels):
    tx.set_fontsize(8)


def refresh():
    full = current_view[0] == "Tüm kulak"
    status = dict(zip(names, chk.get_status()))
    for name, arts in layers.items():
        for art in arts:
            vis = status[name]
            if name == "Kepçe":
                vis = vis and full
            if art in pinna_labels:
                vis = vis and full
            if art in deep_labels:
                vis = vis and not full
            art.set_visible(vis)
    fig.canvas.draw_idle()


def set_view(name):
    current_view[0] = name
    V = VIEWS[name]
    ax.set_xlim(*V["xl"]); ax.set_ylim(*V["yl"]); ax.set_zlim(*V["zl"])
    ax.set_box_aspect(V["asp"], zoom=V["zoom"])
    ax.view_init(elev=V["elev"] if args.elev is None else args.elev,
                 azim=V["azim"] if args.azim is None else args.azim)
    refresh()


chk.on_clicked(lambda _l: refresh())
rad.on_clicked(set_view)
set_view(current_view[0])

# ----------------------------------------------------------- dalga cepheleri
def ring_points(pos, shrink=0.9):
    th_ = np.linspace(0, 2 * np.pi, 48)
    if pos < 0:                                      # kanal dışı: geniş cephe, huniye daralır
        r = 3.5 + 8.5 * (1 - np.exp(pos / 7.0))
        return (np.full_like(th_, pos), r * np.cos(th_), r * np.sin(th_))
    uu = pos / CANAL_L
    c = np.array([np.interp(uu, u, CL[:, k]) for k in range(3)])
    i = min(int(uu * (len(u) - 1)), len(u) - 2)
    T = unit(CL[i + 1] - CL[i])
    N = unit(np.cross(T, (0, 0, 1)))
    B = np.cross(T, N)
    a, b = np.interp(uu, u, RA) * shrink, np.interp(uu, u, RB) * shrink
    P = c[None] + b * np.cos(th_)[:, None] * N[None] + a * np.sin(th_)[:, None] * B[None]
    return P[:, 0], P[:, 1], P[:, 2]


# ----------------------------------------------------------- animasyon
def update(frame):
    t = frame / 30.0
    f = 10 ** sl_f.val
    amp = sl_a.val
    frac = (np.log10(f) - 2) / 2
    w = 2 * np.pi * (0.7 + 1.3 * frac)               # yavaş çekim görsel frekansı
    spacing = 38.0 / (1 + 3.0 * frac)
    speed = 14.0

    for i, ln in enumerate(ring_lines):
        pos = -32 + ((speed * t + i * spacing) % (CANAL_L + 32))
        ln.set_data_3d(*ring_points(pos))
        ln.set_alpha(0.25 + 0.6 * amp)
        ln.set_visible(chk.get_status()[names.index("Sinyal halkaları")]
                       and (pos > -1.0 or current_view[0] == "Tüm kulak"))

    phase = np.sin(w * t)
    d_umbo = 1.3 * amp * phase                        # umbo yer değiştirmesi (görsel abartılı)
    theta = d_umbo / _lever

    # Kulak zarı (umbo en çok oynar)
    disp = d_umbo * (1 - rho_g ** 2)
    pts = DRUM_STATIC + disp[:, None] * N_M
    drum_sc._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])

    # Malleus + incus aynı eksen etrafında döner
    def rot(P):
        return rotate(P, AX_P, AX_D, theta)

    h = rot(MALLEUS_PTS["handle"]); l_handle.set_data_3d(*h.T)
    nk = rot(MALLEUS_PTS["neck"]); l_mneck.set_data_3d(*nk.T)
    p_mhead.set_data_3d(*rot(MALLEUS_PTS["head"]).T)
    p_sproc.set_data_3d(*rot(MALLEUS_PTS["sproc"]).T)
    p_ibody.set_data_3d(*rot(INCUS_PTS["body"]).T)
    l_ishort.set_data_3d(*rot(INCUS_PTS["short"]).T)
    lg = rot(INCUS_PTS["long"]); l_ilong.set_data_3d(*lg.T)
    lent = rot(INCUS_PTS["lent"]); p_lent.set_data_3d(*lent.T)

    # Stapes: lentiküler çıkıntının hareketi kadar oval pencereye pistonlama
    push = N_ST * np.dot(lent[0] - LENT, N_ST)
    p_sthead.set_data_3d(*(ST_HEAD + push)[:, None])
    for ln, c in zip(l_crura, CRURA):
        ln.set_data_3d(*(c + push).T)
    l_foot.set_data_3d(*(FOOTPLATE + push).T)

    # Koklea: yürüyen dalga + frekansa özgü tepe
    sp = greenwood_peak(f)
    env = np.exp(-((sc - sp) / 0.11) ** 2)
    env = 0.12 + 0.88 * env
    ph = 2 * np.pi * 3.0 * sc
    d = amp * env * np.cos(w * t - ph)
    coch_sc.set_array(d)
    coch_sc.set_sizes(10 + 60 * np.abs(d) * env)
    k = int(np.clip(sp * (N_COCH - 1), 0, N_COCH - 1))
    peak_marker.set_data_3d([COCH[k, 0]], [COCH[k, 1]], [COCH[k, 2] + 1.2])

    region = ("tabana yakın (tiz)" if sp < 0.33 else "orta bölge" if sp < 0.66
              else "apekse yakın (pest)")
    info.set_text(f"{f:6.0f} Hz  |  Kokleada en çok uyarılan bölge: {region}")
    sl_f.valtext.set_text(f"{f:.0f} Hz")
    update_labels()


anim = FuncAnimation(fig, update, frames=120, interval=33, blit=False)

if args.save:
    anim.save(args.save, writer="pillow", fps=20, dpi=70)
    print("Kaydedildi:", args.save)
else:
    plt.show()
