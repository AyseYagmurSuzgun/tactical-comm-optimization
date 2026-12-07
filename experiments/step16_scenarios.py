"""Adım 16: üç senaryoda yöntem karşılaştırması.  python -m experiments.step16_scenarios"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from sim.world import synthetic_world, SCENARIOS
from experiments.compare_lib import run_comparison, METHODS

K, N_SEEDS = 3, 10
results = {}
for name in SCENARIOS:
    world = synthetic_world(name, seed=1)
    _, R, _ = run_comparison(world, K=K, n_seeds=N_SEEDS)
    results[name] = R

print("\n" + "=" * 96)
print("Ortalama J (± std), 10 seed:")
print(f"{'Yöntem':11s}" + "".join(f"{n:>22s}" for n in results))
for m in METHODS:
    print(f"{m:11s}" + "".join(f"{results[n][m][:, 0].mean():>14.3f} ± {results[n][m][:, 0].std():<5.3f}" for n in results))

print("\nKullanıcı kapsaması (ortalama):")
for m in METHODS:
    print(f"{m:11s}" + "".join(f"{results[n][m][:, 2].mean():>21.1%} " for n in results))

print("\nToplam throughput (Mbps, ortalama):")
for m in METHODS:
    print(f"{m:11s}" + "".join(f"{results[n][m][:, 3].mean():>21.1f} " for n in results))

print("\nYüzde kazanç (J):")
for n in results:
    R = results[n]
    g = lambda a, b: (R[a][:, 0].mean() - R[b][:, 0].mean()) / abs(R[b][:, 0].mean()) * 100
    print(f"  {n:9s}: PSO/rastgele {g('PSO','Rastgele'):+6.1f}% | GA/rastgele {g('GA','Rastgele'):+6.1f}% | "
          f"PSO/k-means {g('PSO','K-means'):+6.1f}% | GA/k-means {g('GA','K-means'):+6.1f}%")

with open("report/results_scenarios.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["senaryo", "yontem", "J_ort", "J_std", "alan_ort", "kullanici_ort", "throughput_ort"])
    for n in results:
        for m in METHODS:
            a = results[n][m]
            w.writerow([n, m, a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()])

fig, ax = plt.subplots(figsize=(10, 4.8))
width = 0.8 / len(METHODS)
for k, m in enumerate(METHODS):
    mu = [results[n][m][:, 0].mean() for n in results]
    sd = [results[n][m][:, 0].std() for n in results]
    ax.bar(np.arange(len(results)) + k * width, mu, width, yerr=sd, capsize=2, label=m)
ax.set_xticks(np.arange(len(results)) + 0.4 - width / 2); ax.set_xticklabels(list(results))
ax.set_ylabel("Amaç fonksiyonu J"); ax.set_title("Senaryolara göre yöntem karşılaştırması")
ax.grid(axis="y", alpha=0.3); ax.legend(ncol=3, fontsize=8)
plt.savefig("report/figures/step16_scenarios.png", dpi=150, bbox_inches="tight")
plt.show()