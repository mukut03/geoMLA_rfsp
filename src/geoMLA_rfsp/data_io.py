"""Load points, grid, and sample rasters."""
import numpy as np
import pandas as pd
from pathlib import Path
from . import config


def load_points(path=None) -> pd.DataFrame:
    """Load observation points CSV (e.g. meuse: x, y, zinc, dist)."""
    p = path or config.MEUSE_POINTS_PATH
    return pd.read_csv(p)


def load_grid(path=None) -> pd.DataFrame:
    """Load prediction grid CSV (e.g. x, y, dist, optional ffreq)."""
    p = path or config.MEUSE_GRID_PATH
    return pd.read_csv(p)


def sample_raster_at_points(
    raster_path, x_coords, y_coords
) -> np.ndarray:
    """Sample a raster at (x, y) coordinates; return 1d array. Missing/invalid -> NaN."""
    import rasterio
    raster_path = Path(raster_path)
    if not raster_path.exists():
        return np.full(len(x_coords), np.nan, dtype=float)
    values = []
    with rasterio.open(str(raster_path)) as src:
        for x, y in zip(x_coords, y_coords):
            for val in src.sample([(x, y)]):
                v = val[0]
                if np.isnan(v) or (getattr(src, "nodata", None) is not None and v == src.nodata) or (v < -1e30):
                    values.append(np.nan)
                else:
                    values.append(float(v))
    return np.array(values)
