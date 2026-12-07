"""Çalıştır:  python -m tests.test_stage4   (rasterio gerekir; internet gerekmez)"""
import os
import tempfile
import numpy as np
import rasterio
from rasterio.transform import from_origin
from sim.landcover import FOREST, URBAN, WATER, OPEN
from sim.realdata import (dem_tile_name, worldcover_name, bounds_from_center, build_world, map_worldcover)

LAT, LON = 38.35, 38.31
TMP = tempfile.mkdtemp()


def _write(path, arr, dtype):
    # 38-39 K, 38-39 D arası 1000x1000 piksellik sahte karo (0.001 derece/piksel)
    tr = from_origin(38.0, 39.0, 0.001, 0.001)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype=dtype, crs="EPSG:4326", transform=tr) as dst:
        dst.write(arr.astype(dtype), 1)


def _fake_files():
    rows = np.arange(1000)[:, None]                          # satır 0 = kuzey (39 K)
    lat = 39.0 - (rows + 0.5) * 0.001
    dem = np.tile(1000.0 + 1000.0 * (lat - 38.0), (1, 1000))  # kuzeye doğru yükselir
    lc = np.full((1000, 1000), 30, dtype=np.uint8)           # çimen -> açık
    lc[:, 300:500] = 10                                      # orman şeridi
    lc[500:600, :] = 50                                      # yerleşim şeridi
    d, l = os.path.join(TMP, "dem.tif"), os.path.join(TMP, "lc.tif")
    _write(d, dem, "float32"); _write(l, lc, "uint8")
    return d, l


def test_tile_names():
    assert dem_tile_name(LAT, LON) == "Copernicus_DSM_COG_10_N38_00_E038_00_DEM"
    assert worldcover_name(LAT, LON) == "ESA_WorldCover_10m_2021_v200_N36E036_Map.tif"


def test_bounds_size():
    w, s, e, n = bounds_from_center(LAT, LON, 5000.0)
    assert abs((n - s) * 111320 - 5000) < 1 and abs((e - w) * 111320 * np.cos(np.radians(LAT)) - 5000) < 1


def test_worldcover_mapping():
    raw = np.array([[10, 20, 30], [40, 50, 80], [95, 60, 100]])
    lc = map_worldcover(raw)
    assert lc[0, 0] == FOREST and lc[1, 1] == URBAN and lc[1, 2] == WATER and lc[2, 0] == FOREST
    assert lc[0, 1] == OPEN and lc[2, 2] == OPEN


def test_build_world_orientation_and_shape():
    d, l = _fake_files()
    w = build_world("test", LAT, LON, dem_src=d, lc_src=l, subtract_clutter=False, cache_dir=TMP)
    assert w.elev.shape == (100, 100) and w.landcover.shape == (100, 100)
    assert w.elev[-1, 50] > w.elev[0, 50]                    # kuzey (son satır) güneyden yüksek olmalı
    assert w.elev.min() == 0.0


def test_clutter_subtraction_lowers_forest_cells():
    d, l = _fake_files()
    a = build_world("t_a", LAT, LON, dem_src=d, lc_src=l, subtract_clutter=False, cache_dir=TMP)
    b = build_world("t_b", LAT, LON, dem_src=d, lc_src=l, subtract_clutter=True, cache_dir=TMP)
    assert np.array_equal(a.landcover, b.landcover) and (a.landcover == FOREST).any()
    diff = (a.elev - a.elev.min()) - (b.elev - b.elev.min())
    assert not np.allclose(diff, 0)


def test_window_outside_file_raises():
    d, l = _fake_files()
    try:
        build_world("t_c", 40.5, 38.31, dem_src=d, lc_src=l, cache_dir=TMP)
        assert False, "hata beklenirdi"
    except ValueError as e:
        assert "dışında" in str(e)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)