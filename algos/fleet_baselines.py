"""Karma filo için baseline yerleşimler."""
import numpy as np
from scipy.cluster.vq import kmeans2


def random_fleet(prob, rng):
    """Kara araçları rastgele erişilebilir yerlere; İHA'lar rastgele konum ve irtifaya."""
    S = prob.bank.n_sites
    out = []
    for t in prob.types:
        if t == "kara":
            out.append(int(rng.choice(prob.ok_sites)))
        else:
            out.append(int((1 + rng.integers(0, prob.n_uav)) * S + rng.integers(0, S)))
    return np.array(out)


def kmeans_fleet(prob, users, rng):
    """Sezgisel: kullanıcı kümelerinin merkezleri. Baza en uzak kümeleri İHA'lara ver (İHA menzili geniştir),
    kalanını en yakın erişilebilir yerdeki kara araçlarına. İHA en yüksek irtifada.
    Bağlantı kısıtını kontrol ETMEZ."""
    b, S = prob.bank, prob.bank.n_sites
    n = len(prob.types)
    centers, _ = kmeans2(np.asarray(users, dtype=float), n, minit="++", seed=int(rng.integers(1 << 31)))
    centers = np.nan_to_num(centers, nan=b.size_x / 2)
    base_xy = b.sites[prob.base]
    order = np.argsort(-np.hypot(centers[:, 0] - base_xy[0], centers[:, 1] - base_xy[1]))   # uzaktan yakına
    uav_nodes = [k for k, t in enumerate(prob.types) if t == "iha"]
    gnd_nodes = [k for k, t in enumerate(prob.types) if t == "kara"]
    assign = {}
    for node, c in zip(uav_nodes + gnd_nodes, order):
        assign[node] = centers[c]
    out = [None] * n
    for k, t in enumerate(prob.types):
        site = int(b.snap(assign[k])[0])
        if t == "kara":
            out[k] = int(prob.nearest_ok[site])
        else:
            out[k] = int(prob.n_uav * S + site)
    return np.array(out)


def repair_towards_base(prob, idx, steps=20):
    """Baseline'lar bağlantı kısıtını bilmez. Bu onarım, röleleri bazdan yakından uzağa doğru tek tek ele alır:
    bağlantısı kopuk bir röleyi, bağlanana kadar bazın yönünde kademeli çeker (kara araçları en yakın erişilebilir
    konuma yuvarlanır, İHA irtifaları korunur). Yakın röleler önce düzeldiği için uzak röleler onlar üzerinden
    zincirleme bağlanabilir. Hiç bağlanamazsa baz konumuna çekilir."""
    idx = np.array(idx, dtype=int)
    if prob.backhaul_deficit_db(idx).sum() == 0:
        return idx
    b, S = prob.bank, prob.bank.n_sites
    base_xy = b.sites[prob.base]
    order = np.argsort(np.hypot(*(b.sites[b.site_of(idx)] - base_xy).T))        # bazdan yakından uzağa
    for k in order:
        if prob.backhaul_deficit_db(idx)[k] == 0:
            continue
        p0, level = b.sites[int(b.site_of(idx[k]))], int(b.level_of(idx[k]))
        for t in np.linspace(0.05, 1.0, steps):
            s_new = int(b.snap(p0 + t * (base_xy - p0))[0])
            if prob.types[k] == "kara":
                s_new = int(prob.nearest_ok[s_new])
            cand = idx.copy()
            cand[k] = level * S + s_new
            if prob.backhaul_deficit_db(cand)[k] == 0:
                idx = cand
                break
        else:
            idx[k] = level * S + int(b.snap(base_xy)[0])
    return idx