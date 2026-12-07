"""Kullanıcı dağılımı senaryoları."""
import numpy as np


def make_users(seed, n=50, size_m=5000.0, n_clusters=3, cluster_std=400.0, uniform_frac=0.1):
    """Kümelenmiş kullanıcı dağılımı: n_clusters adet Gauss küme + az sayıda dağınık kullanıcı.
    Gerçek sahada birlikler gruplar hâlinde hareket eder, bu yüzden düzgün dağılımdan daha gerçekçidir."""
    rng = np.random.default_rng(seed)
    n_uni = int(round(n * uniform_frac))
    n_clu = n - n_uni
    centers = rng.uniform(0.15 * size_m, 0.85 * size_m, (n_clusters, 2))
    labels = rng.integers(0, n_clusters, n_clu)
    clustered = centers[labels] + rng.normal(0, cluster_std, (n_clu, 2))
    uniform = rng.uniform(0, size_m, (n_uni, 2))
    users = np.vstack([clustered, uniform])
    return np.clip(users, 0.0, size_m - 1e-3)