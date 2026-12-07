"""Adım 10: baseline yerleşimler.  python -m experiments.step10_baselines"""
import numpy as np
import matplotlib.pyplot as plt
from sim.terrain import generate_elevation
from sim.radiomap import RadioMapBank
from sim.scenario import make_users
from algos.baselines import random_placement, grid_placement, kmeans_placement, highest_placement
from experiments.plotting import plot_placement

RES, K = 50.0, 3
elev = generate_elevation(n=100, seed=1)
bank = RadioMapBank(elev, RES, spacing_m=250.0, cache_path="data/bank_s1.npz")
users = make_users(seed=0)
bank.set_users(users)
rng = np.random.default_rng(0)

# Rastgele: 100 tekrar
draws = [random_placement(bank, K, rng) for _ in range(100)]
J = np.array([bank.objective(i) for i in draws])
print(f"Rastgele (100 tekrar): J = {J.mean():.3f} ± {J.std():.3f}  (en iyi {J.max():.3f}, en kötü {J.min():.3f})")

placements = {
    "Rastgele (1 örnek)": draws[0],
    "Grid": grid_placement(bank, K),
    "K-means": kmeans_placement(bank, users, K, rng),
    "En yüksek noktalar": highest_placement(bank, K),
}
print(f"\n{'Yöntem':22s} {'J':>7s} {'alan':>7s} {'kullanıcı':>10s} {'throughput':>11s}")
for name, idx in placements.items():
    m = bank.evaluate(idx)
    print(f"{name:22s} {bank.objective(idx):7.3f} {m['coverage_area']:7.1%} "
          f"{m['coverage_users']:10.1%} {m['total_throughput_mbps']:8.1f} Mbps")

fig, axs = plt.subplots(2, 2, figsize=(11, 10))
for ax, (name, idx) in zip(axs.ravel(), placements.items()):
    im = plot_placement(ax, bank, idx, users, name)
fig.colorbar(im, ax=axs, label="SINR (dB)", shrink=0.8)
plt.savefig("report/figures/step10_baselines.png", dpi=150, bbox_inches="tight")
plt.show()