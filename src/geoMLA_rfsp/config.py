"""Paths and constants for the GeoMLA RFsp package."""
import os
from pathlib import Path

# Package root: directory containing data/ and scripts/
_PKG_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _PKG_ROOT / "data" / "meuse"
OUTPUT_DIR = _PKG_ROOT / "output"

MEUSE_POINTS_PATH = DATA_DIR / "meuse_points.csv"
MEUSE_GRID_PATH = DATA_DIR / "meuse_grid.csv"
AHN_PATH = DATA_DIR / "ahn.asc"
AHN_RDC_PATH = DATA_DIR / "ahn.rdc"
SW_PATH = DATA_DIR / "Meuse_GlobalSurfaceWater_occurrence.tif"

# Quantiles for prediction intervals (1 sd ≈ 68.2%)
QUANTILES = [(1 - 0.682) / 2, 0.5, 1 - (1 - 0.682) / 2]  # [0.159, 0.5, 0.841]

# Optional: color palette for plots (R 'leg' style)
LEG_COLORS = [
    "#0000ff", "#0028d7", "#0050af", "#007986", "#00a15e",
    "#00ca35", "#00f20d", "#1aff00", "#43ff00", "#6bff00",
    "#94ff00", "#bcff00", "#e5ff00", "#fff200", "#ffca00",
    "#ffa100", "#ff7900", "#ff5000", "#ff2800", "#ff0000",
]


def ensure_dirs():
    """Create data and output directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
