"""Gerçek arazi bölgeleri ve sentetik senaryolar.
Seçmek için:  $env:REGION="dag" | "kent" | "acik" | "engebeli" | "engelli"   (varsayılan: dag)"""
import os

REGIONS = {
    "dag":  dict(name="malatya_dag",  lat=38.2377, lon=38.4869,
                 desc="Malatya güneydoğu: dağlık, engebeli bölge"),
    "kent": dict(name="malatya_kent", lat=38.3455, lon=38.3157,
                 desc="Malatya kent merkezi ve güneydeki dağ eteği"),
}


def get_region():
    key = os.environ.get("REGION", "dag")
    if key not in REGIONS:
        raise SystemExit(f"Bilinmeyen REGION '{key}'. Seçenekler: {list(REGIONS)}")
    return key, REGIONS[key]


def load_world(key=None):
    """REGION gerçek bir bölgeyse veriyi indirir/önbellekten yükler, sentetik bir senaryo adıysa onu üretir."""
    key = key or os.environ.get("REGION", "dag")
    from sim.world import SCENARIOS, synthetic_world
    if key in SCENARIOS:
        return key, synthetic_world(key, seed=1)
    if key not in REGIONS:
        raise SystemExit(f"Bilinmeyen REGION '{key}'. Seçenekler: {list(REGIONS) + list(SCENARIOS)}")
    from sim.realdata import build_world
    r = REGIONS[key]
    w = build_world(r["name"], r["lat"], r["lon"], size_m=5000.0, res=50.0,
                    dem_src=os.environ.get("DEM_SRC") or None, lc_src=os.environ.get("LC_SRC") or None)
    return key, w