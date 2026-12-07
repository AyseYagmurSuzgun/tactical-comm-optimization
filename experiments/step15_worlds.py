"""Adım 15: gerçekçi sentetik arazi senaryoları.  python -m experiments.step15_worlds"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap
from sim.world import synthetic_world, slope_deg, SCENARIOS
from sim.landcover import NAMES
from sim.los_helper import los_blocked_fraction

LC_CMAP = ListedColormap(["#e8dca0", "#2e7d32", "#9e9e9e", "#1e88e5"])   # açık, orman, yerleşim, su

fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))
print(f"{'Senaryo':10s} {'yükseklik farkı':>16s} {'ort. eğim':>10s} {'orman':>7s} {'yerleşim':>9s} {'su':>5s} {'LOS kapalı':>11s}")
for col, name in enumerate(SCENARIOS):
    w = synthetic_world(name, seed=1)
    ext = [0, w.size_m, 0, w.size_m]
    ls = LightSource(azdeg=315, altdeg=40)
    rgb = ls.shade(w.elev, cmap=plt.cm.terrain, vert_exag=2.0, dx=w.res, dy=w.res, blend_mode="soft")
    axs[0, col].imshow(rgb, origin="lower", extent=ext)
    axs[0, col].set_title(f"{name}: {w.elev.min():.0f}-{w.elev.max():.0f} m")
    axs[1, col].imshow(w.landcover, origin="lower", extent=ext, cmap=LC_CMAP, vmin=0, vmax=3, interpolation="nearest")
    axs[1, col].set_title(w.desc, fontsize=9)
    for a in axs[:, col]:
        a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
    frac = [np.mean(w.landcover == c) for c in (1, 2, 3)]
    blocked = los_blocked_fraction(w.elev, w.res, (2500.0, 2500.0), 10.0)
    print(f"{name:10s} {w.elev.max()-w.elev.min():13.0f} m {slope_deg(w.elev, w.res).mean():8.1f}° "
          f"{frac[0]:7.0%} {frac[1]:9.0%} {frac[2]:5.0%} {blocked:11.0%}")
handles = [plt.Rectangle((0, 0), 1, 1, color=LC_CMAP(i)) for i in range(4)]
fig.legend(handles, [NAMES[i] for i in range(4)], loc="lower center", ncol=4)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig("report/figures/step15_worlds.png", dpi=150, bbox_inches="tight")
plt.show()