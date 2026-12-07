"""Çalıştır:  python -m tests.test_stage3"""
import numpy as np
from sim.landcover import OPEN, FOREST, URBAN
from sim.world import synthetic_world, SCENARIOS
from sim.propagation import clutter_loss_map_db, path_loss_map_db

RES, F = 50.0, 900e6


def test_world_is_reproducible():
    a, b = synthetic_world("engebeli", seed=3), synthetic_world("engebeli", seed=3)
    assert np.array_equal(a.elev, b.elev) and np.array_equal(a.landcover, b.landcover)


def test_relief_matches_scenario():
    for name, cfg in SCENARIOS.items():
        w = synthetic_world(name)
        assert abs((w.elev.max() - w.elev.min()) - cfg["relief"]) < 1e-6


def test_rugged_is_steeper_than_open():
    from sim.world import slope_deg
    assert slope_deg(synthetic_world("engebeli").elev, RES).mean() > 5 * slope_deg(synthetic_world("acik").elev, RES).mean()


def test_no_clutter_no_loss():
    lc = np.zeros((100, 100), dtype=np.int8)
    assert clutter_loss_map_db(lc, RES, (2500.0, 2500.0), F).max() == 0.0


def test_forest_adds_loss_and_urban_adds_loss():
    lc = np.zeros((100, 100), dtype=np.int8); lc[:, 50:] = FOREST
    loss = clutter_loss_map_db(lc, RES, (1000.0, 2500.0), F)
    assert loss[50, 80] > 10 and loss[50, 20] == 0
    lc2 = np.zeros((100, 100), dtype=np.int8); lc2[:, 50:] = URBAN
    assert clutter_loss_map_db(lc2, RES, (1000.0, 2500.0), F)[50, 80] > 5


def test_clutter_loss_is_included_in_path_loss():
    elev = np.zeros((100, 100)); lc = np.zeros((100, 100), dtype=np.int8); lc[:, 50:] = FOREST
    base = path_loss_map_db(elev, RES, (1000.0, 2500.0), 10, 1.5, F)
    withc = path_loss_map_db(elev, RES, (1000.0, 2500.0), 10, 1.5, F, landcover=lc)
    assert np.all(withc >= base - 1e-9) and (withc - base)[50, 80] > 10


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)