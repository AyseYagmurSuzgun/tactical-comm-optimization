"""Çalıştır:  python -m tests.test_stage2"""
import numpy as np
from sim.terrain import generate_elevation
from sim.link import rx_power_map_dbm
from sim.radiomap import RadioMapBank
from sim.scenario import make_users
from algos.baselines import random_placement, grid_placement, kmeans_placement, highest_placement
from algos.pso import pso
from algos.ga import ga

elev = generate_elevation(n=100, seed=1)
bank = RadioMapBank(elev, 50.0, cache_path="data/bank_s1.npz")
bank.set_users(make_users(0))
K = 3


def test_bank_matches_direct_computation():
    idx = np.array([85, 150, 330])
    maps = np.stack([rx_power_map_dbm(elev, 50.0, tuple(bank.sites[i]), seed=int(i)) for i in idx])
    lin = 10 ** (maps / 10)
    sig = lin.max(0)
    direct = 10 * np.log10(sig / (lin.sum(0) - sig + bank.noise))
    assert np.abs(direct - bank.sinr_map_db(idx)).max() < 0.05


def test_snap_returns_own_site():
    assert np.all(bank.snap(bank.sites) == np.arange(len(bank.sites)))


def test_duplicate_site_is_penalized():
    assert bank.objective([10, 10, 300]) < bank.objective([10, 200, 300])


def test_baselines_give_distinct_sites():
    rng = np.random.default_rng(0)
    for idx in [random_placement(bank, K, rng), grid_placement(bank, K),
                kmeans_placement(bank, bank.users, K, rng), highest_placement(bank, K)]:
        assert len(set(idx.tolist())) == K


def test_optimizers_beat_random_average():
    rng = np.random.default_rng(0)
    rand = np.mean([bank.objective(random_placement(bank, K, rng)) for _ in range(100)])
    assert pso(bank, K, np.random.default_rng(1))[1] > rand
    assert ga(bank, K, np.random.default_rng(1))[1] > rand


def test_convergence_is_monotonic():
    h = pso(bank, K, np.random.default_rng(1))[2]
    assert np.all(np.diff(h) >= -1e-12)

def test_single_user_hoarding_is_not_optimal():
    # Optimizatör birkaç kullanıcıya yığılmamalı: kullanıcıların en az yarısını kapsamalı
    km = kmeans_placement(bank, bank.users, K, np.random.default_rng(0))
    best_pso = pso(bank, K, np.random.default_rng(1))[0]
    assert bank.evaluate(best_pso)["coverage_users"] >= 0.5
    assert bank.objective(best_pso) > bank.objective(km) - 0.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)