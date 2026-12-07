"""Gerçek veri: Copernicus DEM (30 m yükseklik) ve ESA WorldCover (10 m arazi örtüsü).
Uzak dosyalar COG formatında olduğundan yalnızca ilgili pencere indirilir (birkaç yüz KB)."""
import math
import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from sim.landcover import OPEN, FOREST, URBAN, WATER
from sim.world import World

DEM_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif"
LC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/{name}"
M_PER_DEG = 111_320.0

# ESA WorldCover sınıfları -> bizim 4 sınıfımız
WORLDCOVER_MAP = {10: FOREST, 95: FOREST, 50: URBAN, 80: WATER}   # diğerleri: açık arazi


def dem_tile_name(lat, lon):
    la, lo = math.floor(lat), math.floor(lon)
    return (f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_"
            f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM")


def worldcover_name(lat, lon):
    la, lo = 3 * math.floor(lat / 3), 3 * math.floor(lon / 3)
    return (f"ESA_WorldCover_10m_2021_v200_{'N' if la >= 0 else 'S'}{abs(la):02d}"
            f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_Map.tif")


def bounds_from_center(lat, lon, size_m):
    """Merkez ve kenar uzunluğundan (batı, güney, doğu, kuzey) derece sınırları."""
    dlat = size_m / 2 / M_PER_DEG
    dlon = size_m / 2 / (M_PER_DEG * math.cos(math.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def read_window(src_path, bounds, out_hw, resampling):
    """Raster dosyasından (URL veya yerel yol) verilen sınırları okuyup out_hw boyutuna örnekler.
    Dönüş: kuzey üstte olacak şekilde (H, W) dizi."""
    west, south, east, north = bounds
    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2"):
        with rasterio.open(src_path) as src:
            b = src.bounds
            if west < b.left or east > b.right or south < b.bottom or north > b.top:
                raise ValueError(
                    f"İstenen pencere dosyanın dışında kalıyor.\n  İstenen : {bounds}\n  Dosya   : "
                    f"{(b.left, b.bottom, b.right, b.top)}\n  Merkezi karo sınırından uzaklaştırın.")
            win = from_bounds(west, south, east, north, transform=src.transform)
            arr = src.read(1, window=win, out_shape=out_hw, resampling=resampling)
            nodata = src.nodata
    arr = arr.astype(np.float32) if arr.dtype.kind == "f" else arr
    if nodata is not None and arr.dtype.kind == "f":
        arr = np.where(arr == nodata, np.nan, arr)
    return arr


def map_worldcover(raw):
    lc = np.full(raw.shape, OPEN, dtype=np.int8)
    for code, cls in WORLDCOVER_MAP.items():
        lc[raw == code] = cls
    return lc


def build_world(name, lat, lon, size_m=5000.0, res=50.0, dem_src=None, lc_src=None,
                subtract_clutter=True, canopy_m=12.0, building_m=6.0, cache_dir="data"):
    """Gerçek bir bölgeden World nesnesi üretir ve önbelleğe yazar.
    subtract_clutter: Copernicus DEM bir yüzey modelidir (DSM): ağaç ve bina yüksekliğini içerir.
    Orman/yerleşimde ortalama yükseklik çıkarılarak çıplak zemine yaklaşılır; böylece engel etkisi
    arazi örtüsü kaybıyla çift sayılmaz (yaklaşık bir düzeltmedir)."""
    cache = f"{cache_dir}/real_{name}_{lat:.3f}_{lon:.3f}_{int(size_m)}_{int(subtract_clutter)}.npz"
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=False)
        print(f"Gerçek veri önbellekten yüklendi: {cache}")
        return World(name=name, elev=d["elev"], landcover=d["lc"], res=res, desc=str(d["desc"]))

    n = int(size_m / res)
    bounds = bounds_from_center(lat, lon, size_m)
    dem_src = dem_src or DEM_URL.format(tile=dem_tile_name(lat, lon))
    lc_src = lc_src or LC_URL.format(name=worldcover_name(lat, lon))

    print(f"Yükseklik okunuyor: {dem_src}")
    dsm = np.flipud(read_window(dem_src, bounds, (n, n), Resampling.bilinear))
    if np.isnan(dsm).any():
        dsm = np.where(np.isnan(dsm), np.nanmin(dsm), dsm)
    try:
        print(f"Arazi örtüsü okunuyor: {lc_src}")
        raw = np.flipud(read_window(lc_src, bounds, (n, n), Resampling.mode))
        lc = map_worldcover(raw)
    except Exception as e:                                   # arazi örtüsü olmadan devam et
        print(f"UYARI: arazi örtüsü okunamadı ({type(e).__name__}: {e}). Tümü açık arazi varsayılıyor.")
        lc = np.zeros((n, n), dtype=np.int8)

    elev = dsm.astype(np.float64)
    if subtract_clutter:
        elev = elev - canopy_m * (lc == FOREST) - building_m * (lc == URBAN)
    base = float(elev.min())
    elev = elev - base                                       # göreli yükseklik (mutlak rakım önemsiz)
    desc = f"{name}: {lat:.4f}K, {lon:.4f}D, {size_m/1000:.0f}x{size_m/1000:.0f} km, taban rakım {base:.0f} m"

    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache, elev=elev, lc=lc, desc=desc)
    return World(name=name, elev=elev, landcover=lc, res=res, desc=desc)


# ---------------- bölge seçimi için tarama ----------------

def read_overview(lat, lon, size_m=40000.0, n=200, dem_src=None):
    """Merkez etrafında büyük bir pencerenin kaba (size_m/n hücreli) yükseklik haritası."""
    bounds = bounds_from_center(lat, lon, size_m)
    dem_src = dem_src or DEM_URL.format(tile=dem_tile_name(lat, lon))
    dem = np.flipud(read_window(dem_src, bounds, (n, n), Resampling.bilinear))
    return dem, bounds


def rank_windows(dem, bounds, win_m=5000.0, target_relief=400.0, top=8, min_sep_m=5000.0):
    """Kaba haritada win_m x win_m'lik pencereleri tarar; yükseklik farkı (relief) hedefe en yakın olanları
    sıralar. Dönüş: [(relief, lat, lon, row0, col0, cells), ...]"""
    west, south, east, north = bounds
    n = dem.shape[0]
    cell_m = (north - south) * M_PER_DEG / n
    c = max(2, int(round(win_m / cell_m)))
    stride = max(1, c // 5)
    cands = []
    for r in range(0, n - c + 1, stride):
        for q in range(0, n - c + 1, stride):
            w = dem[r:r + c, q:q + c]
            cands.append((float(w.max() - w.min()), r, q))
    cands.sort(key=lambda t: abs(t[0] - target_relief))
    out, centers = [], []
    for relief, r, q in cands:
        yc, xc = (r + c / 2) * cell_m, (q + c / 2) * cell_m          # güneyden/batıdan metre
        if all(math.hypot(yc - y, xc - x) >= min_sep_m for y, x in centers):
            lat = south + yc / M_PER_DEG
            lon = west + xc / (M_PER_DEG * math.cos(math.radians(lat)))
            out.append((relief, lat, lon, r, q, c)); centers.append((yc, xc))
        if len(out) == top:
            break
    return out