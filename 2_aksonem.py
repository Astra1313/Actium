"""2) 9+2 aksonem: dynein kolları, neksin, radyal kollar, merkez çifti."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

fig = plt.figure(figsize=(15, 8))
ax = fig.add_subplot(121, projection="3d")
k2 = fig.add_subplot(122)
t = np.linspace(0, 2*np.pi, 60)
aci = 2*np.pi*np.arange(9)/9
A = [85*np.array([np.cos(a), np.sin(a)]) for a in aci]
B = [A[i] + 18*np.array([np.cos(a+1.74), np.sin(a+1.74)]) for i, a in enumerate(aci)]
MC = [np.array([0, -14]), np.array([0, 14])]
tubuller = [(c, "#2a78c2") for c in A] + [(c, "#f2a93b") for c in B] + [(c, "gray") for c in MC]
L = 192

for c, renk in tubuller:                                   # 3D: protofilament çizgileri
    for a in t[::5]:
        ax.plot([c[0]+11*np.cos(a)]*2, [c[1]+11*np.sin(a)]*2, [0, L], color=renk, lw=0.5)
for z in (16, 48, 80, 112, 144, 176):                      # radyal kollar (şematik aralık)
    for c in A:
        u = c/np.linalg.norm(c)
        ax.plot(*zip(u*74, u*30), [z, z], color="#777777", lw=1)
ax.set(xlim=(-110, 110), ylim=(-110, 110), zlim=(0, L), zlabel="nm")
ax.set_box_aspect((1, 1, 1))
ax.set_title("3D parça: kırmızı dış dynein (24 nm), mor iç dynein")
dis = ax.plot([], [], [], color="red", lw=2)[0]
icd = ax.plot([], [], [], color="purple", lw=2)[0]

def guncelle(f):
    faz = f*0.05
    yari = int(faz) % 2                                    # hangi yarı aktif
    k2.cla(); k2.set_aspect("equal"); k2.axis("off"); k2.set(xlim=(-135, 160), ylim=(-135, 135))
    for c, renk in tubuller:
        k2.plot(c[0]+11*np.cos(t), c[1]+11*np.sin(t), color=renk, lw=3)
    k2.plot(32*np.cos(t), 32*np.sin(t), "--", color="gray")   # merkez kılıfı
    k2.plot([0, 0], [-3, 3], color="black")                   # merkez köprü
    P = [[], []]
    for i in range(9):
        j = (i+1) % 9
        aktif = i != 4 and ((i < 4) == (yari == 0))
        for tip, (ic, z0, adim) in enumerate(((1.07, 12, 24), (0.93, 24, 48))):
            kok = A[i]*ic
            hedef = B[j]*ic
            boy = (0.45 + 0.4*abs(np.sin(np.pi*faz*4))) if aktif else 0.45
            uc = kok + (hedef-kok)*boy
            k2.plot(*zip(kok, uc), color=("red", "purple")[tip], lw=3 if aktif else 1.2)
            for z in range(z0, L, adim):
                dz = 8*np.sin(2*np.pi*(faz*4 - z/96)) if aktif else 0   # güç vuruşu
                P[tip] += [(*kok, z), (*uc, z+dz), (np.nan,)*3]
        k2.plot(*zip(A[i]*0.98, A[j]*0.98), color="green", lw=0.8)      # neksin
        u = A[i]/85
        k2.plot(*zip(u*74, u*34), color="#777777", lw=2)                 # radyal kol
        k2.plot(*(u*33), "o", color="#777777")
        k2.text(*(u*118), str(i+1), ha="center", weight="bold")
    dis.set_data_3d(*np.array(P[0]).T); icd.set_data_3d(*np.array(P[1]).T)
    for n, (metin, renk) in enumerate((("A tübülü (13 pf)", "#2a78c2"), ("B tübülü (10 pf)", "#f2a93b"),
            ("Dış dynein", "red"), ("İç dynein", "purple"), ("Neksin (N-DRC)", "green"),
            ("Radyal kol", "#777777"), ("Merkez çifti + kılıf", "gray"))):
        k2.text(100, 128-11*n, metin, color=renk, fontsize=9)
    k2.set_title("Enine kesit, aktif dubletler: " + ("1-4" if yari == 0 else "6-9"))

anim = FuncAnimation(fig, guncelle, interval=60, cache_frame_data=False)
plt.show()
