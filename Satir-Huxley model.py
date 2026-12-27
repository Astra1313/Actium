"""
Huxley (kas) ve Satir (siliyum) kayan filament modellerinin karşılaştırması.
Huxley 1957:  dn/dt - V dn/dx = f(x)(1-n) - g(x) n
Satir:        delta_l = d * theta
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

f1, g1, g2 = 43.3, 10.0, 209.0                  # 1/s
dx = 0.02
x = np.arange(-1.5, 1.5, dx)                    # x/h: başın bağlanma uzaklığı
f = np.where((x > 0) & (x <= 1), f1*x, 0)
g = np.where(x <= 0, g2, g1*x)

def kararli(V):
    n = np.zeros_like(x)
    for i in range(len(x)-2, -1, -1):
        n[i] = (f[i] + V/dx*n[i+1]) / (f[i] + g[i] + V/dx)
    return n

F0 = np.sum(x*kararli(0))
hizlar = np.linspace(0, 80, 120)
kuvvet = np.array([np.sum(x*kararli(V))/F0 for V in hizlar])
son = np.argmax(kuvvet <= 0) or len(hizlar)

fig, eks = plt.subplots(2, 3, figsize=(16, 9))
(h1, h2, h3), (s1, s2, tb) = eks
plt.subplots_adjust(bottom=0.13, hspace=0.35, wspace=0.3)
sv = Slider(fig.add_axes([0.15, 0.06, 0.25, 0.03]), "Huxley: V (h/s)", 0, 40, valinit=8)
sa = Slider(fig.add_axes([0.55, 0.06, 0.25, 0.03]), "Satir: genlik (rad)", 0, 1.5, valinit=1)
d = {"n": kararli(0), "t": 0.0, "kayma": 0.0}

h3.plot(kuvvet[:son], hizlar[:son], color="black")
nokta = h3.plot([], [], "ro")[0]
h3.set(title="Huxley: kuvvet-hız eğrisi", xlabel="F / F0", ylabel="V (h/s)")
cizgi_n = h2.plot(x, d["n"], color="#27ae60")[0]
h2.set(title="Huxley: bağlı köprü oranı n(x)", xlabel="x / h", ylabel="n", ylim=(0, 1))

tb.axis("off")
satirlar = [["", "Huxley", "Satir"],
    ["ORTAK: ilke", "Filamentler kayar, boy sabit", "Filamentler kayar, boy sabit"],
    ["ORTAK: enerji", "ATP, döngüsel motor", "ATP, döngüsel motor"],
    ["Yapı", "Sarkomer", "9+2 aksonem"],
    ["Filament", "Aktin + miyozin", "Mikrotübül dubletleri"],
    ["Motor", "Miyozin II", "Dynein"],
    ["Düzenleme", "Ca²⁺, troponin", "Merkez çifti, radyal kol"],
    ["Sonuç", "Kısalma (kasılma)", "Bükülme"],
    ["Matematik", "Kinetik: n(x,t), kuvvet", "Geometrik: Δl = d·θ"]]
tablo = tb.table(cellText=satirlar, loc="center", cellLoc="left", colWidths=[0.28, 0.39, 0.39])
tablo.auto_set_font_size(False); tablo.set_fontsize(8.5); tablo.scale(1.1, 1.7)
tb.set_title("Benzerlikler ve farklar")

def guncelle(_):
    V, A = sv.val, sa.val
    for _ in range(100):                                   # Huxley denklemi
        n = d["n"]
        sag = np.append(n[1:], 0)
        d["n"] = n + 0.0003*(V*(sag-n)/dx + f*(1-n) - g*n)
    cizgi_n.set_ydata(d["n"])
    F = np.sum(x*d["n"])/F0
    nokta.set_data([max(F, 0)], [V])

    d["kayma"] = (d["kayma"] + V*0.0015) % 0.5             # sarkomer görünümü
    k = d["kayma"]
    h1.cla(); h1.set(xlim=(-2, 2), ylim=(-1, 1), yticks=[], xticks=[])
    h1.plot([-0.8, 0.8], [0, 0], color="#6c3483", lw=8)
    for yon in (-1, 1):
        for y in (-0.4, 0.4):
            h1.plot([yon*(1.6-k), yon*(0.6-k)], [y, y], color="#c0392b", lw=4)
        h1.axvline(yon*(1.6-k), color="black", lw=4)
        for xm in (0.2, 0.4, 0.6):
            for y in (-0.4, 0.4):
                h1.plot([yon*xm, yon*(xm+0.1)], [0, y*0.85], color="#27ae60")
    h1.set_title(f"Huxley: sarkomer KISALIR (F/F0 = {F:.2f})")

    d["t"] += 0.08
    th = A*np.sin(d["t"])                                  # uçtaki bükülme açısı
    L, yaricap = 10.0, 0.6
    s1.cla(); s1.set(xlim=(-7, 7), ylim=(-0.5, 11.5), aspect="equal")
    for dd, renk in ((yaricap, "#2a78c2"), (-yaricap, "#f2a93b")):
        s = np.linspace(0, L + dd*th, 100); aci = th*s/L
        ds = s[1]-s[0]
        cx, cz = np.cumsum(np.sin(aci))*ds, np.cumsum(np.cos(aci))*ds
        s1.plot(cx + dd*np.cos(aci), cz - dd*np.sin(aci), color=renk, lw=5)
    s1.set_title(f"Satir: siliyum BÜKÜLÜR (θ = {th:+.2f} rad)")

    aciler = np.linspace(-1.5, 1.5, 50)
    s2.cla()
    for dd, renk in ((0.09, "#2a78c2"), (-0.09, "#f2a93b")):
        s2.plot(aciler, dd*aciler, color=renk); s2.plot(th, dd*th, "o", color=renk)
    s2.set(title="Satir: Δl = d·θ", xlabel="θ (rad)", ylabel="uç kayması (µm)")

anim = FuncAnimation(fig, guncelle, interval=60, cache_frame_data=False)
plt.show()
