"""Karma filo: sabit baz + kara araçları + İHA'lar.
Kısıtlar: (1) kara araçları yalnızca erişilebilir yerlere (eğim, su) konabilir,
(2) her röle sabit baza, doğrudan ya da diğer rölelerden geçerek (çok sekmeli), yeterli kaliteli
telsiz bağlantılarıyla ulaşabilmeli (omurga/backhaul).
Karar değişkenleri: kara aracı için (x, y); İHA için (x, y, irtifa seviyesi)."""
import numpy as np
from sim.world import slope_deg
from sim.landcover import WATER

GROUND_HEIGHT = 10.0
UAV_HEIGHTS = [60.0, 120.0]
BANK_HEIGHTS = [GROUND_HEIGHT] + UAV_HEIGHTS
BH_GAIN_DB = 20.0          # bağlantıda yönlü antenlerin toplam kazancı: uç başına ~10 dBi (varsayım)
BH_SNR_MIN_DB = 10.0       # bir bağlantı için gereken en düşük SNR (varsayım)
MAX_SLOPE_DEG = 20.0       # kara aracı için en büyük eğim (varsayım)
BH_PEN_WEIGHT = 2.0        # bağlantı eksikliği cezası (10 dB eksik = 2.0 puan; kısıtın kesin sağlanması için yüksek tutuldu)


def accessible_sites(bank, landcover, max_slope=MAX_SLOPE_DEG):
    """Kara aracının ulaşabildiği aday konumlar: eğim <= max_slope ve su değil."""
    slope = slope_deg(bank.elev, bank.res)
    j = np.clip((bank.sites[:, 0] / bank.res).astype(int), 0, slope.shape[1] - 1)
    i = np.clip((bank.sites[:, 1] / bank.res).astype(int), 0, slope.shape[0] - 1)
    ok = slope[i, j] <= max_slope
    if landcover is not None:
        ok &= landcover[i, j] != WATER
    return ok


class FleetProblem:
    def __init__(self, bank, landcover, node_types, base_site=None):
        assert bank.heights == BANK_HEIGHTS, f"bank yükseklikleri {BANK_HEIGHTS} olmalı"
        self.bank, self.types = bank, list(node_types)
        self.ok = accessible_sites(bank, landcover)
        self.ok_sites = np.where(self.ok)[0]
        d = np.hypot(bank.sites[:, None, 0] - bank.sites[None, self.ok_sites, 0],
                     bank.sites[:, None, 1] - bank.sites[None, self.ok_sites, 1])
        self.nearest_ok = self.ok_sites[np.argmin(d, axis=1)]          # her konum için en yakın erişilebilir konum
        if base_site is None:       # sabit baz: tek başına en geniş alan kapsamasını veren erişilebilir konum
            cov = (bank.lin[self.ok_sites] / bank.noise >= bank.thr_lin).mean(axis=(1, 2))
            base_site = int(self.ok_sites[np.argmax(cov)])
        self.base = int(base_site)
        self.cell_j = np.clip((bank.sites[:, 0] / bank.res).astype(int), 0, bank.elev.shape[1] - 1)
        self.cell_i = np.clip((bank.sites[:, 1] / bank.res).astype(int), 0, bank.elev.shape[0] - 1)
        self.dim = sum(2 if t == "kara" else 3 for t in self.types)
        self.n_uav = len(UAV_HEIGHTS)

    # ---------- karar vektörü <-> aday indeksleri ----------
    def decode(self, x):
        """x in [0,1)^dim -> hareketli düğümlerin aday indeksleri (kısıtlara göre onarılmış)."""
        b, S, pos, out = self.bank, self.bank.n_sites, 0, []
        for t in self.types:
            site = int(b.snap(np.asarray(x[pos:pos + 2]) * b.size_x)[0])
            if t == "kara":
                out.append(int(self.nearest_ok[site])); pos += 2
            else:
                level = 1 + min(int(x[pos + 2] * self.n_uav), self.n_uav - 1)
                out.append(level * S + site); pos += 3
        return np.array(out)

    def full(self, idx):
        return np.concatenate([[self.base], np.asarray(idx, dtype=int)])

    # ---------- bağlantı (çok sekmeli omurga) ----------
    def link_snr_db(self, idx_full):
        """Düğümler arası ikili bağlantı SNR matrisi (dB). Güç, a düğümünün haritasının b düğümünün hücresindeki
        değeridir (alıcı 1.5 m varsayımı, muhafazakâr); iki yönün ortalaması alınır."""
        b = self.bank
        idx_full = np.asarray(idx_full, dtype=int)
        s = b.site_of(idx_full)
        P = b.lin[idx_full[:, None], self.cell_i[s][None, :], self.cell_j[s][None, :]].astype(np.float64)
        P = 0.5 * (P + P.T)
        snr = 10 * np.log10(np.maximum(P, 1e-30) / b.noise) + BH_GAIN_DB
        np.fill_diagonal(snr, np.inf)
        return snr

    def widest_path_to_base(self, idx):
        """Her röle için bazdan en iyi (en zayıf halkası en güçlü) yolun SNR'ı (dB)."""
        W = self.link_snr_db(self.full(idx))
        n = len(W)
        for k in range(n):                                   # maksimin Floyd-Warshall (n küçük)
            W = np.maximum(W, np.minimum(W[:, k:k + 1], W[k:k + 1, :]))
        return W[0, 1:]

    def backhaul_deficit_db(self, idx):
        return np.maximum(0.0, BH_SNR_MIN_DB - self.widest_path_to_base(idx))

    # ---------- değerlendirme ----------
    def objective(self, idx):
        return self.bank.objective(self.full(idx)) - BH_PEN_WEIGHT * float(self.backhaul_deficit_db(idx).sum()) / 10.0

    def fitness(self, x):
        return self.objective(self.decode(x))

    def metrics(self, idx):
        m = self.bank.evaluate(self.full(idx))
        m["backhaul_ok"] = bool(np.all(self.backhaul_deficit_db(idx) == 0))
        m["J"] = self.objective(idx)
        lv = self.bank.level_of(np.asarray(idx))
        up = lv > 0
        m["mean_uav_height"] = float(np.mean([self.bank.heights[l] for l in lv[up]])) if up.any() else float("nan")
        return m