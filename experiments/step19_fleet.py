"""Adım 19: karma filo (kara + İHA), erişilebilirlik ve çok sekmeli omurga bağlantısı.
python -m experiments.step19_fleet     (bölge: $env:REGION="dag" | "kent" | "engebeli" ...)"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from sim.radiomap import RadioMapBank
from sim.scenario import make_users
from sim.fleet import FleetProblem, BANK_HEIGHTS, BH_GAIN_DB, BH_SNR_MIN_DB, MAX_SLOPE_DEG
from experiments.regions import load_world
from experiments.fleet_lib import run_fleet, METHODS
from experiments.plotting import plot_fleet

KEY, world = load_world()
bank = RadioMapBank(world.elev, world.res, h_tx=BANK_HEIGHTS, landcover=world.landcover,
                    cache_path=f"data/bankH_{world.name}.npz")
FLEETS = {"3 kara": ["kara"] * 3, "2 kara + 1 İHA": ["kara", "kara", "iha"], "1 kara + 2 İHA": ["kara", "iha", "iha"]}

results, bests, probs = {}, {}, {}
for fname, types in FLEETS.items():
    prob = FleetProblem(bank, world.landcover, types)
    if not probs:
        print(f"Bölge: {world.name} | erişilebilir konum: {len(prob.ok_sites)}/{bank.n_sites} "
              f"(eğim <= {MAX_SLOPE_DEG:.0f}°) | sabit baz: {bank.sites[prob.base].tolist()}")
        print(f"Bağlantı şartı: SNR >= {BH_SNR_MIN_DB:.0f} dB (toplam yönlü anten kazancı {BH_GAIN_DB:.0f} dB), çok sekmeli")
    print(f"\n[{fname}] 10 seed çalışıyor...")
    results[fname], bests[fname] = run_fleet(world, bank, prob, n_seeds=10, n_random=100)
    probs[fname] = prob

print("\n" + "=" * 112)
print(f"{'Filo':16s} {'Yöntem':9s} {'J':>13s} {'alan':>7s} {'kullanıcı':>10s} {'thr(Mbps)':>10s} "
      f"{'bağlantı':>9s} {'onarım öncesi':>14s} {'İHA irtifa':>11s}")
for fname in FLEETS:
    for m in METHODS:
        a = results[fname][m]
        h = np.nanmean(a[:, 5]) if not np.all(np.isnan(a[:, 5])) else float("nan")
        print(f"{fname:16s} {m:9s} {a[:,0].mean():7.3f}±{a[:,0].std():.3f} {a[:,1].mean():7.3f} {a[:,2].mean():10.3f} "
              f"{a[:,3].mean():10.1f} {a[:,4].mean():9.2f} {a[:,6].mean():14.2f} {h:11.0f}")

print("\nİHA etkisi (PSO ve GA için J, '3 kara' filosuna göre değişim):")
for m in ["PSO", "GA"]:
    base = results["3 kara"][m][:, 0].mean()
    for fname in list(FLEETS)[1:]:
        j = results[fname][m][:, 0].mean()
        u = results[fname][m][:, 2].mean() / results["3 kara"][m][:, 2].mean() - 1
        print(f"  {m:4s} {fname:16s}: J {(j - base) / abs(base) * 100:+6.1f}% | kullanıcı kapsaması {u * 100:+6.1f}%")
print("\nOptimizasyonun baseline'a (onarımlı K-means) kazancı (J):")
for fname in FLEETS:
    R = results[fname]
    g = lambda a: (R[a][:, 0].mean() - R["K-means"][:, 0].mean()) / abs(R["K-means"][:, 0].mean()) * 100
    print(f"  {fname:16s}: PSO {g('PSO'):+6.1f}% | GA {g('GA'):+6.1f}%")

with open(f"report/results_fleet_{KEY}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["filo", "yontem", "J_ort", "J_std", "alan_ort", "kullanici_ort", "throughput_ort", "baglanti_uyumu", "onarim_oncesi_uyum"])
    for fname in FLEETS:
        for m in METHODS:
            a = results[fname][m]
            w.writerow([fname, m, a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(),
                        a[:, 4].mean(), a[:, 6].mean()])

fig, ax = plt.subplots(figsize=(10, 4.8))
width = 0.8 / len(METHODS)
for k, m in enumerate(METHODS):
    mu = [results[f][m][:, 0].mean() for f in FLEETS]; sd = [results[f][m][:, 0].std() for f in FLEETS]
    ax.bar(np.arange(len(FLEETS)) + k * width, mu, width, yerr=sd, capsize=2, label=m)
ax.set_xticks(np.arange(len(FLEETS)) + 0.4 - width / 2); ax.set_xticklabels(list(FLEETS))
ax.set_ylabel("Amaç fonksiyonu J"); ax.set_title(f"Filo bileşimine göre yöntem karşılaştırması ({world.name})")
ax.grid(axis="y", alpha=0.3); ax.legend(ncol=4, fontsize=8)
plt.savefig(f"report/figures/step19_fleet_bars_{KEY}.png", dpi=150, bbox_inches="tight")

# Seed 0 yerleşimleri: karma filo
users = make_users(0, size_m=world.size_m); bank.set_users(users)
fname = "2 kara + 1 İHA"; prob = probs[fname]
fig, axs = plt.subplots(1, 3, figsize=(19, 5.6))
im = plot_fleet(axs[0], bank, prob, bests[fname]["K-means"], users, f"K-means + onarım ({fname})")
plot_fleet(axs[1], bank, prob, bests[fname]["PSO"], users, "PSO")
plot_fleet(axs[2], bank, prob, bests[fname]["GA"], users, "Genetik Algoritma")
fig.colorbar(im, ax=axs, label="SINR (dB)", shrink=0.8)
fig.text(0.5, 0.01, "Siyah kare: sabit baz | Mavi üçgen: kara aracı | Kırmızı elmas: İHA (irtifa) | Beyaz kesikli: bağlantı", ha="center", fontsize=9)
plt.savefig(f"report/figures/step19_fleet_placements_{KEY}.png", dpi=150, bbox_inches="tight")
plt.show()