"""1) Mikrotübül: alfa/beta dimerleri ve dinamik kararsızlık (GTP başlığı)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

R, rng = 11.2, np.random.default_rng()
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(121, projection="3d")
g = fig.add_subplot(122)
d = {"n": 10.0, "buyuyor": True, "t": [], "boy": []}   # n: dimer sayısı (8 nm)

def guncelle(f):
    if d["buyuyor"]:
        d["n"] += 0.35
        if rng.random() < 0.012 or d["n"] > 28: d["buyuyor"] = False   # katastrofi
    else:
        d["n"] -= 1.0
        if d["n"] < 6 or rng.random() < 0.04: d["buyuyor"] = True      # kurtulma
    n = int(max(d["n"], 4))
    P, C, S = [], [], []
    for k in range(13):                       # 13 protofilament
        a = 2*np.pi*k/13
        for m in range(2*n):                  # monomerler: çift=alfa, tek=beta
            ustten = 2*n - 1 - m
            r = R
            if not d["buyuyor"] and ustten < 6:
                r += (6 - ustten)**2 * 0.35   # küçülürken uçlar dışa kıvrılır
            P.append((r*np.cos(a), r*np.sin(a), 4*m + 12*k/13))
            if m % 2 == 0: C.append("#2a78c2")                 # alfa (GTP sabit)
            elif d["buyuyor"] and ustten < 6: C.append("#2ca02c")  # beta-GTP
            else: C.append("#f2a93b")                          # beta-GDP
    P = np.array(P)
    ax.cla()
    ax.scatter(*P.T, c=C, s=28)
    ax.set(xlim=(-30, 30), ylim=(-30, 30), zlim=(0, 250), zlabel="nm")
    ax.set_box_aspect((1, 1, 2.5))
    ax.set_title("mavi: α | turuncu: β-GDP | yeşil: β-GTP başlığı\nalt: (-) uç, üst: (+) uç")
    ax.text(0, 0, 245, "BÜYÜME" if d["buyuyor"] else "KÜÇÜLME (katastrofi)", ha="center")
    d["t"].append(f*0.1); d["boy"].append(n*8)
    g.cla(); g.plot(d["t"][-300:], d["boy"][-300:], color="black")
    g.set(title="Dinamik kararsızlık", xlabel="zaman (keyfi)", ylabel="boy (nm)", ylim=(0, 250))

anim = FuncAnimation(fig, guncelle, interval=80, cache_frame_data=False)
plt.show()
