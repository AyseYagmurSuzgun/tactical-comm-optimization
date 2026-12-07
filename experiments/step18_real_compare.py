"""Adım 18: gerçek arazide yöntem karşılaştırması. python -m experiments.step18_real_compare"""
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from sim.realdata import build_world
from sim.scenario import make_users
from algos.baselines import kmeans_placement
from algos.pso import pso
from algos.ga import ga
from experiments.compare_lib import run_comparison, METHODS
from experiments.plotting import plot_placement
from experiments.regions import get_region

KEY, REG = get_region()
NAME, LAT, LON = REG["name"], REG["lat"], REG["lon"]          # step17_real_world.py ile aynı olmalı
K, N_SEEDS = 3, 10
DEM_SRC = os.environ.get("DEM_SRC") or None
LC_SRC = os.environ.get("LC_SRC") or None

world = build_world(NAME, LAT, LON, size_m=5000.0, res=50.0, dem_src=DEM_SRC, lc_src=LC_SRC)
bank, R, hist = run_comparison(world, K=K, n_seeds=N_SEEDS)

print("\n" + "=" * 100)
cols = ["J", "Kapsama (alan)", "Kapsama (kullanıcı)", "Toplam throughput (Mbps)"]
print(f"{'Yöntem':11s}" + "".join(f"{c:>26s}" for c in cols))
for m in METHODS:
    a = R[m]
    print(f"{m:11s}" + "".join(f"{a[:, j].mean():>14.3f} ± {a[:, j].std():<8.3f}" for j in range(4)))
print("\nYüzde kazanç (ortalamaya göre):")
for ref in ["Rastgele", "K-means"]:
    for m in ["K-means", "PSO", "GA"]:
        if m == ref:
            continue
        g = [(R[m][:, j].mean() - R[ref][:, j].mean()) / abs(R[ref][:, j].mean()) * 100 for j in (0, 2, 3)]
        print(f"  {m:8s} vs {ref:9s}: J {g[0]:+6.1f}% | kullanıcı kapsaması {g[1]:+6.1f}% | throughput {g[2]:+6.1f}%")

with open(f"report/results_real_{KEY}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["yontem", "J_ort", "J_std", "alan_ort", "kullanici_ort", "throughput_ort", "throughput_std"])
    for m in METHODS:
        a = R[m]
        w.writerow([m, a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(), a[:, 3].std()])

fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (j, title) in zip(axs, [(0, "Amaç fonksiyonu J"), (2, "Kapsama (kullanıcı)"), (3, "Toplam throughput (Mbps)")]):
    ax.boxplot([R[m][:, j] for m in METHODS], showmeans=True)
    ax.set_xticklabels(METHODS, rotation=30); ax.set_title(f"{title} (gerçek arazi)"); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"report/figures/step18_real_boxplot_{KEY}.png", dpi=150, bbox_inches="tight")

# Seed 0 için yerleşimler
users = make_users(0, size_m=world.size_m); bank.set_users(users)
km = kmeans_placement(bank, users, K, np.random.default_rng(0))
p_idx, _, _ = pso(bank, K, np.random.default_rng(1))
g_idx, _, _ = ga(bank, K, np.random.default_rng(1))
fig, axs = plt.subplots(1, 3, figsize=(19, 5.3))
im = plot_placement(axs[0], bank, km, users, "K-means (baseline)")
plot_placement(axs[1], bank, p_idx, users, "PSO")
plot_placement(axs[2], bank, g_idx, users, "Genetik Algoritma")
fig.colorbar(im, ax=axs, label="SINR (dB)", shrink=0.8)
plt.savefig(f"report/figures/step18_real_placements_{KEY}.png", dpi=150, bbox_inches="tight")
plt.show()