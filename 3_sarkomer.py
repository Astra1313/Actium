"""3) Kas: sarkomer + tek çapraz köprü (Ca2+, troponin, tropomiyozin, ATP)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import RadioButtons

fig, (s, m, g) = plt.subplots(3, 1, figsize=(12, 10), height_ratios=[3, 3, 1.5])
plt.subplots_adjust(left=0.2, hspace=0.45)
mod = RadioButtons(fig.add_axes([0.01, 0.45, 0.14, 0.12]), ["Normal", "Ca²⁺ yok", "ATP yok"])
d = {"SL": 2500.0, "faz": 0.0, "g": []}
EVRE = ["1) Ca²⁺ troponine bağlanır, tropomiyozin kayar", "2) Miyozin başı (ADP+Pi) aktine bağlanır",
        "3) Pi ayrılır: güç vuruşu, sonra ADP ayrılır", "4) Yeni ATP bağlanır: baş ayrılır",
        "5) ATP → ADP+Pi: baş yeniden kurulur"]

def guncelle(f):
    durum = mod.value_selected
    if durum == "Normal":
        d["faz"] = (d["faz"] + 0.04) % 5
        d["SL"] = max(2000, d["SL"] - 2.5)
    elif durum == "Ca²⁺ yok":
        d["SL"] = min(2500, d["SL"] + 4); d["faz"] = 4.99
    else:
        d["faz"] = 2.99                                   # rigor: baş bağlı kalır
    SL, faz, yari = d["SL"], d["faz"], d["SL"]/2

    s.cla(); s.set(xlim=(-1300, 1300), ylim=(-100, 110), yticks=[], xlabel="nm")
    for y in (-60, 0, 60):                                # kalın filamentler
        s.plot([-800, 800], [y, y], color="#6c3483", lw=6)
        for x in np.arange(120, 800, 70):
            for yon in (-1, 1):
                for ust in (-1, 1):
                    s.plot([yon*x, yon*(x+30)], [y, y+ust*17], color="#27ae60", lw=1.5)
    for y in (-90, -30, 30, 90):                          # ince filamentler
        for yon in (-1, 1):
            s.plot([yon*yari, yon*(yari-1000)], [y, y], color="#c0392b", lw=3)
    for x in (-yari, yari):
        s.axvline(x, color="black", lw=4); s.text(x, 100, "Z", ha="center")
    s.axvline(0, color="gray", ls=":"); s.text(0, 100, "M", ha="center")
    s.set_title(f"Sarkomer {SL:.0f} nm | A bandı 1600 | I bandı {SL-1600:.0f} | H bölgesi {SL-2000:.0f}")

    # Yakın plan (şematik)
    m.cla(); m.set(xlim=(-10, 90), ylim=(-25, 30)); m.axis("off")
    ca = durum != "Ca²⁺ yok" and faz < 4.9
    kayma = -12*np.clip(faz-2, 0, 1) if faz < 3 else 0
    x = np.arange(-5, 95, 5.5) + kayma
    m.plot(x, np.full_like(x, 15), "o", ms=17, color="#e8796b")
    m.plot(x, 15 - (3.5 if not ca else -3.5) + np.sin(x/6), color="#1f618d", lw=4)  # tropomiyozin
    for tx in (x[3], x[10]):
        m.plot(tx, 19, "s", ms=12, color="#f1c40f")
        if ca: m.text(tx, 23, "Ca²⁺", ha="center")
    m.plot([0, 90], [-18, -18], color="#6c3483", lw=10)
    if faz < 1:   bas, et = (48, 0), "ADP + Pi"
    elif faz < 2: bas, et = (48, 0 + 11*(faz-1)), "ADP + Pi"
    elif faz < 3: bas, et = (48 + kayma, 11), "ADP" if durum != "ATP yok" else "boş (rigor)"
    elif faz < 4: bas, et = (36, 11 - 11*(faz-3)), "ATP"
    else:         bas, et = (36 + 12*(faz-4), 0), "ADP + Pi"
    m.plot([30, 36, bas[0]], [-18, -10, bas[1]], color="#27ae60", lw=5)
    m.plot(*bas, "o", ms=24, color="#27ae60")
    m.text(bas[0]+6, bas[1]-3, et, weight="bold")
    m.set_title("Çapraz köprü: " + ("Gevşeme: bağlanma yeri kapalı" if durum == "Ca²⁺ yok"
                else "Ölüm katılığı: baş ayrılamıyor" if durum == "ATP yok" else EVRE[int(faz)]))

    d["g"] = (d["g"] + [SL])[-250:]
    g.cla(); g.plot(d["g"], color="black"); g.set(ylim=(1950, 2550), ylabel="boy (nm)")

anim = FuncAnimation(fig, guncelle, interval=60, cache_frame_data=False)
plt.show()
