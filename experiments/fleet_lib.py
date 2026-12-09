"""Karma filo karşılaştırması: Rastgele / K-means (onarımlı baseline'lar) / PSO / GA."""
import numpy as np
from sim.scenario import make_users
from algos.fleet_baselines import random_fleet, kmeans_fleet, repair_towards_base
from algos.generic import pso_opt, ga_opt

METHODS = ["Rastgele", "K-means", "PSO", "GA"]
# satır: (J, alan, kullanıcı, throughput, bağlantı uyumu, ort. İHA irtifası, onarım öncesi uyum)


def run_fleet(world, bank, prob, n_seeds=10, n_random=100, verbose=False):
    rows = {m: [] for m in METHODS}
    best = {}

    def rec(name, idx, raw_ok=None):
        m = prob.metrics(idx)
        rows[name].append((m["J"], m["coverage_area"], m["coverage_users"], m["total_throughput_mbps"],
                           float(m["backhaul_ok"]), m["mean_uav_height"],
                           float(m["backhaul_ok"]) if raw_ok is None else float(raw_ok)))

    def rec_baseline(name, raw):
        ok_before = prob.backhaul_deficit_db(raw).sum() == 0
        rec(name, repair_towards_base(prob, raw), raw_ok=ok_before)

    for seed in range(n_seeds):
        users = make_users(seed, size_m=world.size_m)
        bank.set_users(users)
        rng = np.random.default_rng(1000 + seed)
        for _ in range(n_random):
            rec_baseline("Rastgele", random_fleet(prob, rng))
        km = kmeans_fleet(prob, users, rng)
        rec_baseline("K-means", km)
        x, _, _ = pso_opt(prob.fitness, prob.dim, np.random.default_rng(2000 + seed))
        idx = prob.decode(x); rec("PSO", idx)
        if seed == 0:
            best["K-means"], best["PSO"] = repair_towards_base(prob, km), idx
        x, _, _ = ga_opt(prob.fitness, prob.dim, np.random.default_rng(3000 + seed))
        idx = prob.decode(x); rec("GA", idx)
        if seed == 0:
            best["GA"] = idx
        if verbose:
            print(f"    seed {seed} tamam")
    return {m: np.array(v) for m, v in rows.items()}, best