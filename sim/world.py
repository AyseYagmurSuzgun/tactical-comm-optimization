"""Dünya modeli: yükseklik + arazi örtüsü. Sentetik (gerçekçi) senaryolar burada üretilir."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter
from sim.landcover import OPEN, FOREST, URBAN, WATER


@dataclass
class World:
    name: str
    elev: np.ndarray            # (H, W) m
    landcover: np.ndarray       # (H, W) int8: 0 açık, 1 orman, 2 yerleşim, 3 su
    res: float                  # hücre boyutu (m)
    desc: str = ""

    @property
    def size_m(self):
        return self.elev.shape[1] * self.res


def fbm_field(n, hurst, rng):
    """Kesirli Brown hareketi (fBm) alanı: spektral sentez.
    hurst: 0-1. Büyük değer = pürüzsüz arazi, küçük değer = pürüzlü arazi.
    Dönüş: 0-1 arasına ölçeklenmiş (n, n) alan. Periyodik sınır artefaktını önlemek için 2n üretilip kırpılır."""
    m = 2 * n
    k = np.sqrt(np.fft.fftfreq(m)[:, None] ** 2 + np.fft.fftfreq(m)[None, :] ** 2)
    k[0, 0] = 1.0
    amp = k ** (-(hurst + 1.0))
    amp[0, 0] = 0.0
    noise = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
    f = np.fft.ifft2(amp * noise).real[:n, :n]
    return (f - f.min()) / (f.max() - f.min())


def slope_deg(elev, res):
    gy, gx = np.gradient(elev, res)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def make_landcover(elev, res, rng, forest_frac, urban_frac, water_frac):
    """Arazi örtüsü: orman orta yüksekliklerde ve topaklar hâlinde; yerleşim düz ve alçak yerlerde;
    su en alçak, düz bölgelerde."""
    n = elev.shape[0]
    lc = np.full(elev.shape, OPEN, dtype=np.int8)
    e = (elev - elev.min()) / max(elev.max() - elev.min(), 1e-9)
    slope = slope_deg(elev, res)

    if forest_frac > 0:
        noise = gaussian_filter(rng.normal(size=(n, n)), 3.0)
        noise = (noise - noise.mean()) / noise.std()
        score = noise - 2.5 * (e - 0.45) ** 2 / 0.25          # orman ~ orta yüksekliklerde daha olası
        thr = np.quantile(score, 1 - forest_frac)
        lc[score >= thr] = FOREST

    if urban_frac > 0:
        noise = gaussian_filter(rng.normal(size=(n, n)), 2.0)
        score = noise - 3.0 * e - 0.15 * slope                # düz ve alçak yerler
        thr = np.quantile(score, 1 - urban_frac)
        lc[(score >= thr) & (slope < 8)] = URBAN

    if water_frac > 0:
        score = -elev - 0.5 * slope
        thr = np.quantile(score, 1 - water_frac)
        lc[score >= thr] = WATER
    return lc


# Senaryo tanımları (proje planındaki 3 ortam)
SCENARIOS = {
    "acik":     dict(hurst=0.90, relief=40.0,  power=1.0, ridge=0.0, forest=0.05, urban=0.02, water=0.00,
                     desc="Açık arazi: hafif dalgalı, az engel"),
    "engebeli": dict(hurst=0.75, relief=450.0, power=1.4, ridge=0.45, forest=0.25, urban=0.02, water=0.00,
                     desc="Engebeli arazi: yüksek yükseklik farkı, sırtlar ve vadiler"),
    "engelli":  dict(hurst=0.80, relief=120.0, power=1.2, ridge=0.20, forest=0.35, urban=0.15, water=0.02,
                     desc="Yoğun engelli arazi: orman ve yerleşim"),
}


def synthetic_world(name, seed=1, n=100, res=50.0):
    cfg = SCENARIOS[name]
    rng = np.random.default_rng(seed + 100 * list(SCENARIOS).index(name))   # her senaryo farklı arazi
    f = fbm_field(n, cfg["hurst"], rng)
    if cfg["ridge"] > 0:                                       # sırt dokusu: 1 - |2f - 1|
        ridged = 1.0 - np.abs(2.0 * fbm_field(n, cfg["hurst"], rng) - 1.0)
        f = (1 - cfg["ridge"]) * f + cfg["ridge"] * ridged
        f = (f - f.min()) / (f.max() - f.min())
    elev = cfg["relief"] * f ** cfg["power"]
    lc = make_landcover(elev, res, rng, cfg["forest"], cfg["urban"], cfg["water"])
    return World(name=name, elev=elev, landcover=lc, res=res, desc=cfg["desc"])