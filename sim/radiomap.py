"""Radyo haritası bankası: tüm aday konumların (ve istenirse birden çok anten yüksekliğinin)
alınan güç haritaları önceden hesaplanır. Bir yerleşimin değerlendirmesi milisaniyenin altında sürer."""
import os
import time
import numpy as np
from scipy.spatial.distance import pdist
from sim.terrain import sample_height
from sim.link import (rx_power_map_dbm, noise_dbm, H_TX,
                      SINR_THRESHOLD_DB, BANDWIDTH_HZ)

SINR_CAP_DB = 30.0   # throughput normalizasyonu için SINR üst sınırı
THR_CAP_MBPS = BANDWIDTH_HZ * np.log2(1 + 10 ** (SINR_CAP_DB / 10)) / 1e6   # tek kullanıcıya tüm bant: ~49.8 Mbps
UTIL_NORM = np.log2(1 + THR_CAP_MBPS)


class RadioMapBank:
    """h_tx: tek yükseklik (m) veya yükseklik listesi. Aday indeksi = seviye * n_sites + konum_indeksi."""

    def __init__(self, elev, res, spacing_m=250.0, h_tx=H_TX, cache_path=None, landcover=None):
        self.elev, self.res = elev, res
        H, W = elev.shape
        self.size_x, self.size_y = W * res, H * res
        self.spacing = spacing_m
        self.nx = int(self.size_x / spacing_m)
        self.ny = int(self.size_y / spacing_m)
        xs = (np.arange(self.nx) + 0.5) * spacing_m
        ys = (np.arange(self.ny) + 0.5) * spacing_m
        gx, gy = np.meshgrid(xs, ys)
        self.sites = np.column_stack([gx.ravel(), gy.ravel()])          # (S, 2)
        self.n_sites = len(self.sites)
        self.site_elev = sample_height(elev, res, self.sites[:, 0], self.sites[:, 1])
        self.heights = [float(h) for h in np.atleast_1d(h_tx)]
        self.noise = 10 ** (noise_dbm() / 10)                            # mW
        self.thr_lin = 10 ** (SINR_THRESHOLD_DB / 10)
        self.users = None

        hk = str(self.heights[0]) if len(self.heights) == 1 else "-".join(f"{h:g}" for h in self.heights)
        key = f"{elev.sum():.3f}_{spacing_m}_{hk}_{0 if landcover is None else int(landcover.sum())}"
        if cache_path and os.path.exists(cache_path):
            data = np.load(cache_path, allow_pickle=False)
            if str(data["key"]) == key:
                self.lin = data["lin"]
                print(f"Radyo haritaları önbellekten yüklendi: {self.lin.shape}")
                return
        total = len(self.heights) * self.n_sites
        print(f"{total} aday için radyo haritası hesaplanıyor...")
        t0 = time.time()
        self.lin = np.empty((total, H, W), dtype=np.float32)
        for li, h in enumerate(self.heights):
            for i, p in enumerate(self.sites):
                dbm = rx_power_map_dbm(elev, res, tuple(p), h, seed=i, landcover=landcover)
                self.lin[li * self.n_sites + i] = 10 ** (dbm / 10)
            print(f"  yükseklik {h:g} m tamam  ({time.time()-t0:.0f} s)")
        if cache_path:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            np.savez(cache_path, lin=self.lin, key=key)
        print(f"Hazır ({time.time()-t0:.0f} s)")

    # ---------- indeks yardımcıları ----------
    def site_of(self, idx):
        return np.asarray(idx) % self.n_sites

    def level_of(self, idx):
        return np.asarray(idx) // self.n_sites

    def set_users(self, users_xy):
        self.users = np.asarray(users_xy)
        ux, uy = self.users.T
        j = np.clip((ux / self.res).astype(int), 0, self.elev.shape[1] - 1)
        i = np.clip((uy / self.res).astype(int), 0, self.elev.shape[0] - 1)
        self.u_lin = self.lin[:, i, j].astype(np.float64)               # (C, U)

    def snap(self, xy):
        """Sürekli (x, y) koordinatlarını en yakın aday konumun indeksine çevirir (ilk yükseklik seviyesi)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        ix = np.clip((xy[:, 0] / self.spacing).astype(int), 0, self.nx - 1)
        iy = np.clip((xy[:, 1] / self.spacing).astype(int), 0, self.ny - 1)
        return iy * self.nx + ix

    def sinr_map_db(self, idx):
        maps = self.lin[np.asarray(idx)].astype(np.float64)
        sig = maps.max(axis=0)
        return 10 * np.log10(sig / (maps.sum(axis=0) - sig + self.noise))

    def evaluate(self, idx):
        idx = np.asarray(idx)
        K = len(idx)
        maps = self.lin[idx]
        sig = maps.max(axis=0)
        sinr = sig / (maps.sum(axis=0) - sig + self.noise)
        cov_area = float(np.mean(sinr >= self.thr_lin))
        um = self.u_lin[idx]
        serving = um.argmax(axis=0)
        s = um.max(axis=0)
        u_sinr = s / (um.sum(axis=0) - s + self.noise)
        covered = u_sinr >= self.thr_lin
        share = np.maximum(np.bincount(serving[covered], minlength=K), 1)
        # Adaptif modülasyonun üst sınırı: throughput hesabında SINR 30 dB'de doyar
        u_eff = np.minimum(u_sinr, 10 ** (SINR_CAP_DB / 10))
        thr = np.where(covered, BANDWIDTH_HZ / share[serving] * np.log2(1 + u_eff), 0.0)   # bit/s; kapsanmayan = 0
        thr_mbps = thr / 1e6
        return {
            "coverage_area": cov_area,
            "coverage_users": float(covered.mean()),
            "total_throughput_mbps": float(thr_mbps.sum()),
            "mean_user_throughput_mbps": float(thr_mbps.mean()),
            "min_user_throughput_mbps": float(thr_mbps.min()),
            "utility": float(np.mean(np.log2(1 + thr_mbps)) / UTIL_NORM),
        }

    def objective(self, idx, w1=0.5, w2=0.5, d_min=500.0, pen_weight=0.5):
        """J = w1*kapsama + w2*fayda - ceza"""
        idx = np.asarray(idx)
        m = self.evaluate(idx)
        kapsama = 0.5 * (m["coverage_area"] + m["coverage_users"])
        penalty = 0.0
        if len(idx) > 1:
            d = pdist(self.sites[self.site_of(idx)])
            penalty = pen_weight * float(np.sum(np.maximum(0.0, (d_min - d) / d_min)))
        return w1 * kapsama + w2 * m["utility"] - penalty