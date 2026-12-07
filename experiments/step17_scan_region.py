"""Adım 17a: bölge seçimi. Merkez etrafında 40x40 km'lik bölgeyi tarar, 5x5 km'lik aday pencereleri sıralar.
python -m experiments.step17_scan_region"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.patches import Rectangle
from sim.realdata import read_overview, rank_windows, M_PER_DEG

LAT, LON = 38.35, 38.31            # Malatya merkezi (yaklaşık)
TARGET_RELIEF = 400.0              # aranan yükseklik farkı (m); engebeli ama kullanılabilir
DEM_SRC = os.environ.get("DEM_SRC") or None

dem, bounds = read_overview(LAT, LON, size_m=40000.0, n=200, dem_src=DEM_SRC)
west, south, east, north = bounds
cands = rank_windows(dem, bounds, win_m=5000.0, target_relief=TARGET_RELIEF, top=8)
print(f"Taranan bölge: {south:.3f}-{north:.3f} K, {west:.3f}-{east:.3f} D; "
      f"rakım {np.nanmin(dem):.0f}-{np.nanmax(dem):.0f} m")
print(f"\n{'No':>3s} {'Enlem':>9s} {'Boylam':>9s} {'Yükseklik farkı':>16s}")
for k, (relief, lat, lon, r, q, c) in enumerate(cands, 1):
    print(f"{k:>3d} {lat:9.4f} {lon:9.4f} {relief:13.0f} m")

ls = LightSource(azdeg=315, altdeg=40)
cell_m = (north - south) * M_PER_DEG / dem.shape[0]
rgb = ls.shade(dem, cmap=plt.cm.terrain, vert_exag=1.0, dx=cell_m, dy=cell_m, blend_mode="soft")
fig, ax = plt.subplots(figsize=(8.5, 8))
ax.imshow(rgb, origin="lower", extent=[0, 40, 0, 40])
for k, (relief, lat, lon, r, q, c) in enumerate(cands, 1):
    ax.add_patch(Rectangle((q * cell_m / 1000, r * cell_m / 1000), c * cell_m / 1000, c * cell_m / 1000,
                           fill=False, ec="red", lw=1.5))
    ax.text((q + c / 2) * cell_m / 1000, (r + c / 2) * cell_m / 1000, str(k), color="red",
            ha="center", va="center", fontsize=12, weight="bold",
            bbox=dict(fc="white", alpha=0.6, pad=1))
ax.set_xlabel("Batıdan uzaklık (km)"); ax.set_ylabel("Güneyden uzaklık (km)")
ax.set_title(f"Aday 5x5 km pencereler (hedef yükseklik farkı {TARGET_RELIEF:.0f} m)")
plt.savefig("report/figures/step17_region_scan.png", dpi=150, bbox_inches="tight")
plt.show()