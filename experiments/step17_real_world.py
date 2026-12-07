"""Adım 17b: gerçek arazi (Copernicus DEM + ESA WorldCover). python -m experiments.step17_real_world
Koordinatı değiştirmek için LAT/LON'u düzenleyin."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap
from sim.realdata import build_world
from sim.world import slope_deg
from sim.landcover import NAMES
from sim.los_helper import los_blocked_fraction
from experiments.regions import get_region

KEY, REG = get_region()
NAME, LAT, LON = REG["name"], REG["lat"], REG["lon"]           # step17_scan_region çıktısından seçtiğiniz pencerenin merkezi
DEM_SRC = os.environ.get("DEM_SRC") or None
LC_SRC = os.environ.get("LC_SRC") or None

w = build_world(NAME, LAT, LON, size_m=5000.0, res=50.0, dem_src=DEM_SRC, lc_src=LC_SRC, subtract_clutter=True)
frac = [np.mean(w.landcover == c) for c in (1, 2, 3)]
print(f"\n{w.desc}")
print(f"Yükseklik farkı : {w.elev.max() - w.elev.min():.0f} m")
print(f"Ortalama eğim   : {slope_deg(w.elev, w.res).mean():.1f}°  (en büyük {slope_deg(w.elev, w.res).max():.1f}°)")
print(f"Orman {frac[0]:.0%} | Yerleşim {frac[1]:.0%} | Su {frac[2]:.0%}")
print(f"Görüş hattı kapalı (merkez, 10 m anten): {los_blocked_fraction(w.elev, w.res, (2500.0, 2500.0), 10.0):.0%}")

LC_CMAP = ListedColormap(["#e8dca0", "#2e7d32", "#9e9e9e", "#1e88e5"])
ext = [0, w.size_m, 0, w.size_m]
fig, axs = plt.subplots(1, 2, figsize=(13, 5.8))
rgb = LightSource(azdeg=315, altdeg=40).shade(w.elev, cmap=plt.cm.terrain, vert_exag=2.0,
                                             dx=w.res, dy=w.res, blend_mode="soft")
axs[0].imshow(rgb, origin="lower", extent=ext)
axs[0].set_title(f"Gerçek arazi: {w.elev.min():.0f}-{w.elev.max():.0f} m (göreli)")
axs[1].imshow(w.landcover, origin="lower", extent=ext, cmap=LC_CMAP, vmin=0, vmax=3, interpolation="nearest")
axs[1].set_title("Arazi örtüsü (ESA WorldCover)")
for a in axs:
    a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
handles = [plt.Rectangle((0, 0), 1, 1, color=LC_CMAP(i)) for i in range(4)]
fig.legend(handles, [NAMES[i] for i in range(4)], loc="lower center", ncol=4)
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(f"report/figures/step17_real_world_{KEY}.png", dpi=150, bbox_inches="tight")
plt.show()