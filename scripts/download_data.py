"""
Download or copy all data needed to run the Meuse RFsp demo.
Creates data/meuse/ and fetches ahn.asc, ahn.rdc, Meuse_GlobalSurfaceWater_occurrence.tif from
GitHub (thengl/GeoMLA). meuse_points.csv and meuse_grid.csv should already exist in data/meuse/
(bundled in repo or copied from GeoMLA).
"""
import sys
import urllib.request
from pathlib import Path

# Project root: parent of scripts/
ROOT = Path(__file__).resolve().parent.parent
DATA_MEUSE = ROOT / "data" / "meuse"
GEOMLA_RAW = "https://raw.githubusercontent.com/thengl/GeoMLA/master/RF_vs_kriging/data/meuse"

FILES = [
    "ahn.asc",
    "ahn.rdc",
    "Meuse_GlobalSurfaceWater_occurrence.tif",
]


def download_one(filename: str) -> bool:
    url = f"{GEOMLA_RAW}/{filename}"
    dest = DATA_MEUSE / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  Skip (exists): {filename}")
        return True
    try:
        print(f"  Downloading {filename} ...")
        urllib.request.urlretrieve(url, dest)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  OK: {dest}")
            return True
        print(f"  WARNING: downloaded file empty or missing")
        return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def main():
    DATA_MEUSE.mkdir(parents=True, exist_ok=True)
    print("Data directory:", DATA_MEUSE)
    print("Checking CSVs...")
    for name in ["meuse_points.csv", "meuse_grid.csv"]:
        p = DATA_MEUSE / name
        if p.exists() and p.stat().st_size > 0:
            print(f"  OK: {name}")
        else:
            print(f"  MISSING: {name} (copy from GeoMLA RF_vs_kriging/data/meuse/ or run R export_meuse_data.R)")
    print("Downloading rasters from thengl/GeoMLA...")
    ok = 0
    for f in FILES:
        if download_one(f):
            ok += 1
    print(f"\nDone. {ok}/{len(FILES)} raster(s) available.")
    if ok < len(FILES):
        print("If downloads failed (e.g. 404), clone https://github.com/thengl/GeoMLA and copy")
        print("  RF_vs_kriging/data/meuse/*.asc, *.rdc, *.tif  into  data/meuse/")
    return 0 if ok == len(FILES) else 1


if __name__ == "__main__":
    sys.exit(main())
