"""
Satir'in kayan mikrotübül modeli (9+2 aksonem), 3D animasyon.
Kurulum:  pip install numpy matplotlib
Çalıştır: python satir_model.py

Temel fikir: Mikrotübüllerin boyu DEĞİŞMEZ. Dynein kolları komşu dubleti
kaydırır; neksin ve bazal cisim bu kaymayı bükülmeye çevirir.
Uçtaki yer değiştirme:  delta_l = d * theta
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

L = 10.0          # siliyum boyu (um)
R = 0.8           # çizim yarıçapı (um), görünsün diye büyütüldü
R_GERCEK = 0.09   # gerçeğe yakın yarıçap (um)

s = np.linspace(0, 1.3 * L, 400)         # merkez eksen boyunca yay uzunluğu
phi = np.arange(9) * 2 * np.pi / 9       # dublet açıları (1 numara +x'te)

def theta(t, A):
    """Bükülme açısı theta(s,t). Tabanda 0 (dubletler bazal cisme bağlı)."""
    return A * (1 - np.exp(-s / 1.5)) * np.sin(2 * np.pi * (s / L - t))

def merkez_egri(th):
    ds = s[1] - s[0]
    x = np.concatenate([[0], np.cumsum(np.sin((th[1:] + th[:-1]) / 2) * ds)])
    z = np.concatenate([[0], np.cumsum(np.cos((th[1:] + th[:-1]) / 2) * ds)])
    return x, z

def nokta(sq, dx, dy, th, x, z):
    """Merkez eksende sq konumundan (dx, dy) kadar kaydırılmış 3D nokta."""
    a = np.interp(sq, s, th)
    return (np.interp(sq, s, x) + dx * np.cos(a),
            dy * np.ones_like(a),
            np.interp(sq, s, z) - dx * np.sin(a))

fig = plt.figure(figsize=(13, 7))
ax = fig.add_subplot(121, projection="3d")
bar_ax = fig.add_subplot(122)
plt.subplots_adjust(bottom=0.17)

ax.set(xlim=(-6, 6), ylim=(-6, 6), zlim=(0, 11),
       xlabel="x (um)", ylabel="y (um)", zlabel="z (um)")
ax.set_box_aspect((12, 12, 11))
ax.set_title("9+2 aksonem (kırmızı: aktif dynein)")

renk = plt.cm.turbo(np.linspace(0.05, 0.95, 9))
dubletler = [ax.plot([], [], [], lw=3, color=c)[0] for c in renk]
merkez = [ax.plot([], [], [], lw=2, color="gray")[0] for _ in range(2)]
uclar = [ax.plot([], [], [], "o", color=c)[0] for c in renk]
neksin = ax.plot([], [], [], lw=0.7, color="black", alpha=0.35)[0]
dynein = ax.plot([], [], [], lw=2.5, color="red")[0]

cubuk = bar_ax.bar(range(1, 10), np.zeros(9), color=renk)
bar_ax.set(ylim=(-0.3, 0.3), xticks=range(1, 10), xlabel="Dublet no",
           ylabel="Uç kayması (um, gerçek ölçek)",
           title="Satir bağıntısı: delta_l = d × theta(uç)")
bar_ax.axhline(0, color="black", lw=0.8)

s_A = Slider(fig.add_axes([0.2, 0.07, 0.6, 0.03]), "Bükülme genliği (rad)", 0, 1.4, valinit=0.9)
s_v = Slider(fig.add_axes([0.2, 0.03, 0.6, 0.03]), "Hız", 0, 3, valinit=1)
durum = {"t": 0.0}

def guncelle(_):
    durum["t"] += 0.015 * s_v.val
    t, A = durum["t"], s_A.val
    th = theta(t, A)
    dth = theta(t + 0.001, A) - th          # bükülmenin değişim yönü
    x, z = merkez_egri(th)

    malzeme = []                            # her dublette: malzeme boyu -> s
    for i, p in enumerate(phi):
        d = R * np.cos(p)
        boy = s - d * th                    # ofset eğrinin yay uzunluğu
        malzeme.append(boy)
        s_uc = np.interp(L, boy, s)         # dublet boyu hep L
        dubletler[i].set_data_3d(*nokta(np.linspace(0, s_uc, 120), d, R * np.sin(p), th, x, z))
        uclar[i].set_data_3d(*nokta(np.array([s_uc]), d, R * np.sin(p), th, x, z))
        cubuk[i].set_height(R_GERCEK * np.cos(p) * np.interp(L, s, th))

    for cizgi, y in zip(merkez, (-0.2, 0.2)):
        cizgi.set_data_3d(*nokta(np.linspace(0, L, 120), 0, y, th, x, z))

    nx, dy_ = [[], [], []], [[], [], []]
    for sigma in np.linspace(0.8, L - 0.5, 11):   # dublet üzerindeki sabit noktalar
        P = []
        for i, p in enumerate(phi):
            sq = np.interp(sigma, malzeme[i], s)
            P.append(nokta(sq, R * np.cos(p), R * np.sin(p), th, x, z))
        yon = np.interp(sigma, s, dth)
        for i in range(9):
            j = (i + 1) % 9
            for k in range(3):
                nx[k] += [P[i][k], P[j][k], np.nan]
            # 1-4 ve 6-9 numaralı dubletlerin dyneinleri sırayla çalışır
            if (i < 4 and yon < 0) or (i > 4 and yon > 0):
                for k in range(3):
                    dy_[k] += [P[i][k], (P[i][k] + P[j][k]) / 2, np.nan]
    neksin.set_data_3d(*np.array(nx, dtype=float))
    dynein.set_data_3d(*np.array(dy_, dtype=float))

anim = FuncAnimation(fig, guncelle, interval=40, cache_frame_data=False)
plt.show()
