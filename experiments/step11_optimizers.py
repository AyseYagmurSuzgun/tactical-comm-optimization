"""Adım 11-12: PSO ve GA, tek senaryo.  python -m experiments.step11_optimizers"""
import time
import numpy as np
import matplotlib.pyplot as plt
from sim.terrain import generate_elevation
from sim.radiomap import RadioMapBank
from sim.scenario import make_users
from algos.baselines import kmeans_placement
from algos.pso import pso
from algos.ga import ga
from experiments.plotting import plot_placement

RES, K = 50.0, 3
elev = generate_elevation(n=100, seed=1)
bank = RadioMapBank(elev, RES, spacing_m=250.0, cache_path="data/bank_s1.npz")
users = make_users(seed=0)
bank.set_users(users)

km = kmeans_placement(bank, users, K, np.random.default_rng(0))
t0 = time.time(); p_idx, p_J, p_hist = pso(bank, K, np.random.default_rng(1)); tp = time.time() - t0
t0 = time.time(); g_idx, g_J, g_hist = ga(bank, K, np.random.default_rng(1)); tg = time.time() - t0
print(f"K-means: J={bank.objective(km):.3f}")
print(f"PSO    : J={p_J:.3f}  ({tp:.2f} s)  {bank.evaluate(p_idx)}")
print(f"GA     : J={g_J:.3f}  ({tg:.2f} s)  {bank.evaluate(g_idx)}")

fig, axs = plt.subplots(1, 3, figsize=(19, 5.3))
im = plot_placement(axs[0], bank, km, users, "K-means (baseline)")
plot_placement(axs[1], bank, p_idx, users, "PSO")
plot_placement(axs[2], bank, g_idx, users, "Genetik Algoritma")
fig.colorbar(im, ax=axs, label="SINR (dB)", shrink=0.8)
plt.savefig("report/figures/step11_placements.png", dpi=150, bbox_inches="tight")

plt.figure(figsize=(6.5, 4.5))
plt.plot(p_hist, label="PSO"); plt.plot(g_hist, label="GA")
plt.axhline(bank.objective(km), color="gray", ls="--", label="K-means")
plt.xlabel("İterasyon / nesil"); plt.ylabel("En iyi J"); plt.grid(alpha=0.3); plt.legend()
plt.title("Yakınsama (tek çalıştırma)")
plt.savefig("report/figures/step11_convergence.png", dpi=150, bbox_inches="tight")
plt.show()