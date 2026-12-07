"""Adım 13: 10 seed ile yöntem karşılaştırması.  python -m experiments.step12_compare"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from sim.terrain import generate_elevation
from sim.radiomap import RadioMapBank
from sim.scenario import make_users
from algos.baselines import random_placement, grid_placement, kmeans_placement, highest_placement
from algos.pso import pso
from algos.ga import ga

RES, K, N_SEEDS, N_RANDOM = 50.0, 3, 10, 100
elev = generate_elevation(n=100, seed=1)
bank = RadioMapBank(elev, RES, spacing_m=250.0, cache_path="data/bank_s1.npz")

METHODS = ["Rastgele", "Grid", "En yüksek", "K-means", "PSO", "GA"]
rows = {m: [] for m in METHODS}          # her satır: (J, alan, kullanıcı, throughput, min_thr)
hist = {"PSO": [], "GA": []}


def record(name, idx):
    m = bank.evaluate(idx)
    rows[name].append((bank.objective(idx), m["coverage_area"], m["coverage_users"],
                       m["total_throughput_mbps"], m["min_user_throughput_mbps"]))


for seed in range(N_SEEDS):
    users = make_users(seed)
    bank.set_users(users)
    rng = np.random.default_rng(1000 + seed)
    for _ in range(N_RANDOM):
        record("Rastgele", random_placement(bank, K, rng))
    record("Grid", grid_placement(bank, K))
    record("En yüksek", highest_placement(bank, K))
    record("K-means", kmeans_placement(bank, users, K, rng))
    idx, _, h = pso(bank, K, np.random.default_rng(2000 + seed)); record("PSO", idx); hist["PSO"].append(h)
    idx, _, h = ga(bank, K, np.random.default_rng(3000 + seed)); record("GA", idx); hist["GA"].append(h)
    print(f"seed {seed} tamam")

R = {m: np.array(v) for m, v in rows.items()}
cols = ["J", "Kapsama (alan)", "Kapsama (kullanıcı)", "Toplam throughput (Mbps)"]
print("\n" + "=" * 100)
print(f"{'Yöntem':11s}" + "".join(f"{c:>26s}" for c in cols))
for m in METHODS:
    a = R[m]
    print(f"{m:11s}" + "".join(f"{a[:, j].mean():>14.3f} ± {a[:, j].std():<8.3f}" for j in range(4)))

print("\nYüzde kazanç (ortalamaya göre):")
for ref in ["Rastgele", "K-means"]:
    for m in ["K-means", "PSO", "GA"]:
        if m == ref:
            continue
        g = [(R[m][:, j].mean() - R[ref][:, j].mean()) / R[ref][:, j].mean() * 100 for j in (0, 2, 3)]
        print(f"  {m:8s} vs {ref:9s}: J {g[0]:+6.1f}% | kullanıcı kapsaması {g[1]:+6.1f}% | throughput {g[2]:+6.1f}%")

with open("report/results_compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["yontem", "J_ort", "J_std", "alan_ort", "kullanici_ort", "throughput_ort", "throughput_std"])
    for m in METHODS:
        a = R[m]
        w.writerow([m, a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 2].mean(),
                    a[:, 3].mean(), a[:, 3].std()])

# Kutu grafiği
fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (j, title) in zip(axs, [(0, "Amaç fonksiyonu J"), (2, "Kapsama (kullanıcı)"), (3, "Toplam throughput (Mbps)")]):
    ax.boxplot([R[m][:, j] for m in METHODS], showmeans=True)
    ax.set_xticklabels(METHODS, rotation=30)
    ax.set_title(title); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("report/figures/step12_boxplot.png", dpi=150, bbox_inches="tight")

# Yakınsama (seed ortalaması ± std)
plt.figure(figsize=(6.5, 4.5))
for name in ["PSO", "GA"]:
    h = np.array(hist[name]); mu, sd = h.mean(0), h.std(0)
    plt.plot(mu, label=name); plt.fill_between(range(len(mu)), mu - sd, mu + sd, alpha=0.2)
plt.axhline(R["K-means"][:, 0].mean(), color="gray", ls="--", label="K-means (ort.)")
plt.axhline(R["Rastgele"][:, 0].mean(), color="red", ls=":", label="Rastgele (ort.)")
plt.xlabel("İterasyon / nesil"); plt.ylabel("En iyi J"); plt.grid(alpha=0.3); plt.legend()
plt.title(f"Yakınsama ({N_SEEDS} seed, ortalama ± std)")
plt.savefig("report/figures/step12_convergence.png", dpi=150, bbox_inches="tight")
plt.show()