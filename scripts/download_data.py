"""
Download or copy all data needed to run the Meuse RFsp demo.
Creates data/meuse/ and fetches ahn.asc, ahn.rdc, Meuse_GlobalSurfaceWater_occurrence.tif from
GitHub (thengl/GeoMLA), or copies from a local GeoMLA clone if the download fails (e.g. SSL).
meuse_points.csv and meuse_grid.csv are bundled in the repo.
"""
import sys
import urllib.request
import ssl
import shutil
from pathlib import Path

# Project root: parent of scripts/
ROOT = Path(__file__).resolve().parent.parent
DATA_MEUSE = ROOT / "data" / "meuse"
GEOMLA_RAW = "https://raw.githubusercontent.com/thengl/GeoMLA/master/RF_vs_kriging/data/meuse"

# Possible local GeoMLA clone (sibling of geoMLA_rfsp or inside repo)
GEOMLA_LOCAL_CANDIDATES = [
    ROOT.parent / "GeoMLA" / "RF_vs_kriging" / "data" / "meuse",
    Path("/Users/mukutm/GeoMLA/RF_vs_kriging/data/meuse"),
]

RASTER_FILES = [
    "ahn.asc",
    "ahn.rdc",
    "Meuse_GlobalSurfaceWater_occurrence.tif",
]


def download_one(filename: str, use_ssl_verify: bool = True) -> bool:
    url = f"{GEOMLA_RAW}/{filename}"
    dest = DATA_MEUSE / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  Skip (exists): {filename}")
        return True
    try:
        print(f"  Downloading {filename} ...")
        ctx = None if use_ssl_verify else ssl.create_default_context()
        if ctx is None:
            urllib.request.urlretrieve(url, dest)
        else:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, context=ctx) as resp:
                with open(dest, "wb") as f:
                    f.write(resp.read())
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  OK: {dest}")
            return True
        print(f"  WARNING: downloaded file empty or missing")
        return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def copy_from_local(filename: str) -> bool:
    dest = DATA_MEUSE / filename
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for meuse_dir in GEOMLA_LOCAL_CANDIDATES:
        src = meuse_dir / filename
        if src.exists() and src.stat().st_size > 0:
            print(f"  Copying {filename} from {meuse_dir} ...")
            shutil.copy2(src, dest)
            print(f"  OK: {dest}")
            return True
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
    print("Fetching rasters (download, then fallback: copy from local GeoMLA)...")
    ok = 0
    for f in RASTER_FILES:
        if download_one(f):
            ok += 1
        elif download_one(f, use_ssl_verify=False):
            ok += 1
        elif copy_from_local(f):
            ok += 1
    print(f"\nDone. {ok}/{len(RASTER_FILES)} raster(s) available.")
    if ok < len(RASTER_FILES):
        print("If still missing, clone https://github.com/thengl/GeoMLA and copy")
        print("  RF_vs_kriging/data/meuse/*.asc, *.rdc, *.tif  into  data/meuse/")
    return 0 if ok == len(RASTER_FILES) else 1


if __name__ == "__main__":
    sys.exit(main())
