"""Gerçek arazi bölgeleri. Seçmek için:  $env:REGION="dag"  (veya "kent"); varsayılan: dag"""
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