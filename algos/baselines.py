"""Baseline (referans) yerleşimler: rastgele, grid, k-means, en yüksek nokta."""
import numpy as np
from scipy.cluster.vq import kmeans2


def _nearest_unique(bank, points):
    chosen = []
    for p in points:
        d = np.hypot(bank.sites[:, 0] - p[0], bank.sites[:, 1] - p[1])
        for c in np.argsort(d, kind="stable"):   # eşit uzaklıkta her platformda aynı sonuç
            if c not in chosen:
                chosen.append(int(c)); break
    return np.array(chosen)


def random_placement(bank, K, rng):
    return rng.choice(len(bank.sites), size=K, replace=False)


def grid_placement(bank, K):
    n = int(np.ceil(np.sqrt(K)))
    cs = (np.arange(n) + 0.5) * bank.size_x / n
    pts = [(x, y) for y in cs for x in cs][:K]
    return _nearest_unique(bank, pts)


def kmeans_placement(bank, users, K, rng):
    centers, _ = kmeans2(np.asarray(users, dtype=float), K, minit="++",
                         seed=int(rng.integers(1 << 31)))
    centers = np.nan_to_num(centers, nan=bank.size_x / 2)
    return _nearest_unique(bank, centers)


def highest_placement(bank, K, min_sep=1000.0):
    chosen = []
    for c in np.argsort(-bank.site_elev):
        if all(np.hypot(*(bank.sites[c] - bank.sites[o])) >= min_sep for o in chosen):
            chosen.append(int(c))
        if len(chosen) == K:
            break
    return np.array(chosen)