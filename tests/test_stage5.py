"""Çalıştır:  python -m tests.test_stage5   (ilk çalıştırmada ~20-30 sn radyo haritası hesaplar)"""
import numpy as np
from sim.world import synthetic_world, slope_deg
from sim.radiomap import RadioMapBank
from sim.fleet import FleetProblem, BANK_HEIGHTS, BH_SNR_MIN_DB, MAX_SLOPE_DEG
from algos.fleet_baselines import random_fleet, kmeans_fleet, repair_towards_base
from algos.generic import pso_opt
from sim.scenario import make_users

w = synthetic_world("engebeli")
bank = RadioMapBank(w.elev, w.res, spacing_m=500.0, h_tx=BANK_HEIGHTS, landcover=w.landcover,
                    cache_path="data/bankH_test500.npz")
bank.set_users(make_users(0))
S = bank.n_sites


def test_multi_height_indexing():
    assert bank.lin.shape[0] == len(BANK_HEIGHTS) * S
    idx = np.array([5, S + 5, 2 * S + 5])
    assert np.all(bank.site_of(idx) == 5) and list(bank.level_of(idx)) == [0, 1, 2]


def test_higher_antenna_gives_stronger_signal_on_average():
    m0, m1, m2 = (np.log10(bank.lin[k * S:(k + 1) * S] + 1e-30).mean() for k in range(3))
    assert m1 > m0 and m2 > m0


def test_accessibility_excludes_steep_sites():
    prob = FleetProblem(bank, w.landcover, ["kara", "kara", "iha"])
    sl = slope_deg(bank.elev, bank.res)
    j = (bank.sites[:, 0] / bank.res).astype(int); i = (bank.sites[:, 1] / bank.res).astype(int)
    assert prob.ok.sum() < S and np.all(sl[i[prob.ok], j[prob.ok]] <= MAX_SLOPE_DEG)


def test_decode_respects_node_types():
    prob = FleetProblem(bank, w.landcover, ["kara", "kara", "iha"])
    rng = np.random.default_rng(0)
    for _ in range(50):
        idx = prob.decode(rng.random(prob.dim))
        assert prob.ok[bank.site_of(idx[0])] and prob.ok[bank.site_of(idx[1])]     # kara: erişilebilir
        assert bank.level_of(idx[0]) == 0 and bank.level_of(idx[1]) == 0
        assert bank.level_of(idx[2]) in (1, 2)                                      # İHA: yüksek seviye


def test_link_matrix_is_symmetric():
    prob = FleetProblem(bank, w.landcover, ["kara", "kara", "iha"])
    snr = prob.link_snr_db(prob.full(random_fleet(prob, np.random.default_rng(1))))
    fin = np.where(np.isinf(snr), 0, snr)
    assert np.allclose(fin, fin.T) and np.all(np.isinf(np.diag(snr)))


def test_widest_path_uses_relay_hop():
    prob = FleetProblem(bank, w.landcover, ["kara", "kara"])
    chain = np.array([[np.inf, 30.0, -50.0],      # baz - röle1 güçlü, baz - röle2 zayıf
                      [30.0, np.inf, 25.0],       # röle1 - röle2 güçlü
                      [-50.0, 25.0, np.inf]])
    prob.link_snr_db = lambda idx_full: chain
    assert abs(prob.widest_path_to_base([0, 0])[1] - 25.0) < 1e-9        # baz->röle1->röle2: en zayıf halka 25 dB
    assert prob.backhaul_deficit_db([0, 0]).sum() == 0


def test_disconnected_fleet_is_penalized():
    prob = FleetProblem(bank, w.landcover, ["kara", "kara", "kara"])
    rng = np.random.default_rng(2)
    far = None
    for _ in range(500):
        c = random_fleet(prob, rng)
        if prob.backhaul_deficit_db(c).sum() > 0:
            far = c; break
    assert far is not None
    assert prob.objective(far) < bank.objective(prob.full(far))


def test_repair_makes_fleet_connected_or_collapses_to_base():
    prob = FleetProblem(bank, w.landcover, ["kara", "kara", "iha"])
    rng = np.random.default_rng(3)
    for _ in range(20):
        r = repair_towards_base(prob, random_fleet(prob, rng))
        assert prob.backhaul_deficit_db(r).sum() == 0


def test_pso_finds_connected_fleet():
    prob = FleetProblem(bank, w.landcover, ["kara", "kara", "iha"])
    ok = 0
    for seed in (1, 2, 3):
        x, _, hist = pso_opt(prob.fitness, prob.dim, np.random.default_rng(seed), iters=100)
        assert np.all(np.diff(hist) >= -1e-12)
        ok += prob.metrics(prob.decode(x))["backhaul_ok"]
    assert ok >= 2                                    # çoğu çalıştırma bağlantı kısıtını sağlamalı


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)