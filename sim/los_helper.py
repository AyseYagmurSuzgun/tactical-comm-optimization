"""Küçük yardımcı: bir vericiden görüş hattı kapalı hücre oranı."""
import numpy as np
from sim.propagation import los_profile_maps
from sim.link import F_HZ, H_RX


def los_blocked_fraction(elev, res, tx_xy, h_tx):
    clearance, _ = los_profile_maps(elev, res, tx_xy, h_tx, H_RX, F_HZ)
    return float(np.mean(clearance > 0))