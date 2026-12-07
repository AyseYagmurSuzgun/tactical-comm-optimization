"""Bir dünya (arazi + örtü) üzerinde baseline / PSO / GA karşılaştırması."""
import numpy as np
from sim.radiomap import RadioMapBank
from sim.scenario import make_users
from algos.baselines import random_placement, grid_placement, kmeans_placement, highest_placement
from algos.pso import pso
from algos.ga import ga

METHODS = ["Rastgele", "Grid", "En yüksek", "K-means", "PSO", "GA"]


def run_comparison(world, K=3, n_seeds=10, n_random=100, cache_dir="data", verbose=True):
    bank = RadioMapBank(world.elev, world.res, spacing_m=250.0, landcover=world.landcover,
                        cache_path=f"{cache_dir}/bank_{world.name}.npz")
    rows = {m: [] for m in METHODS}
    hist = {"PSO": [], "GA": []}

    def record(name, idx):
        m = bank.evaluate(idx)
        rows[name].append((bank.objective(idx), m["coverage_area"], m["coverage_users"],
                           m["total_throughput_mbps"], m["min_user_throughput_mbps"]))

    for seed in range(n_seeds):
        users = make_users(seed, size_m=world.size_m)
        bank.set_users(users)
        rng = np.random.default_rng(1000 + seed)
        for _ in range(n_random):
            record("Rastgele", random_placement(bank, K, rng))
        record("Grid", grid_placement(bank, K))
        record("En yüksek", highest_placement(bank, K))
        record("K-means", kmeans_placement(bank, users, K, rng))
        idx, _, h = pso(bank, K, np.random.default_rng(2000 + seed)); record("PSO", idx); hist["PSO"].append(h)
        idx, _, h = ga(bank, K, np.random.default_rng(3000 + seed)); record("GA", idx); hist["GA"].append(h)
        if verbose:
            print(f"  [{world.name}] seed {seed} tamam")
    R = {m: np.array(v) for m, v in rows.items()}
    return bank, R, hist