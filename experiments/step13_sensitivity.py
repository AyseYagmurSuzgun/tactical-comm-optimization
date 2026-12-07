"""Adım 14: düğüm sayısına duyarlılık.  python -m experiments.step13_sensitivity"""
import numpy as np
import matplotlib.pyplot as plt
from sim.terrain import generate_elevation
from sim.radiomap import RadioMapBank
from sim.scenario import make_users
from algos.baselines import random_placement, kmeans_placement
from algos.pso import pso

RES, N_SEEDS = 50.0, 5
elev = generate_elevation(n=100, seed=1)
bank = RadioMapBank(elev, RES, spacing_m=250.0, cache_path="data/bank_s1.npz")
Ks = [2, 3, 4, 5]
res = {"Rastgele": [], "K-means": [], "PSO": []}
for K in Ks:
    acc = {m: [] for m in res}
    for seed in range(N_SEEDS):
        users = make_users(seed); bank.set_users(users)
        rng = np.random.default_rng(seed)
        acc["Rastgele"] += [bank.evaluate(random_placement(bank, K, rng))["coverage_users"] for _ in range(50)]
        acc["K-means"].append(bank.evaluate(kmeans_placement(bank, users, K, rng))["coverage_users"])
        acc["PSO"].append(bank.evaluate(pso(bank, K, np.random.default_rng(seed))[0])["coverage_users"])
    for m in res:
        res[m].append((np.mean(acc[m]), np.std(acc[m])))
    print(f"K={K}: " + " | ".join(f"{m} %{res[m][-1][0]*100:.1f}" for m in res))

plt.figure(figsize=(6.5, 4.5))
for m in res:
    mu = np.array([r[0] for r in res[m]]) * 100; sd = np.array([r[1] for r in res[m]]) * 100
    plt.errorbar(Ks, mu, yerr=sd, marker="o", capsize=3, label=m)
plt.xticks(Ks); plt.xlabel("Verici sayısı (K)"); plt.ylabel("Kullanıcı kapsaması (%)")
plt.grid(alpha=0.3); plt.legend(); plt.title("Düğüm sayısına duyarlılık")
plt.savefig("report/figures/step13_sensitivity.png", dpi=150, bbox_inches="tight")
plt.show()