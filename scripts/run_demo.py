"""
Run the full Meuse RFsp pipeline using the geoMLA_rfsp package.
Expects data in data/meuse/ (run scripts/download_data.py first).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add src to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from geoMLA_rfsp import config
from geoMLA_rfsp.data_io import load_points, load_grid, sample_raster_at_points
from geoMLA_rfsp.buffer_distances import build_buffer_distance_features
from geoMLA_rfsp.covariates import add_raster_covariates, ensure_ffreq, spc_transform
from geoMLA_rfsp.rfsp import fit_rfsp, predict_rfsp
from geoMLA_rfsp.kriging import fit_ok, predict_ok, fit_uk, predict_uk

config.ensure_dirs()


def main():
    print("Loading data...")
    points = load_points()
    grid = load_grid()
    xy_obs = points[["x", "y"]].to_numpy(np.float64)
    y = points["zinc"].to_numpy(np.float64)
    xy_grid = grid[["x", "y"]].to_numpy(np.float64)

    print("Buffer distances...")
    dist_train, dist_pred = build_buffer_distance_features(xy_obs, xy_grid)

    print("RFsp (buffers only)...")
    rf_buffers = fit_rfsp(dist_train, y)
    med, lo, hi = predict_rfsp(rf_buffers, dist_pred)
    grid["zinc_rfd"] = med
    if lo is not None:
        grid["zinc_rfd_range"] = (hi - lo) / 2
    print(f"  OOB R²: {getattr(rf_buffers, 'oob_score_', None):.4f}")

    print("RFsp (coords only)...")
    rf_coords = fit_rfsp(xy_obs, y)
    med_c, lo_c, hi_c = predict_rfsp(rf_coords, xy_grid)
    grid["zinc_rfc"] = med_c
    if lo_c is not None:
        grid["zinc_rfc_range"] = (hi_c - lo_c) / 2

    print("Ordinary Kriging...")
    ok = fit_ok(xy_obs[:, 0], xy_obs[:, 1], y, y_log=True)
    if ok is not None:
        zinc_ok, zinc_ok_range = predict_ok(ok, xy_grid[:, 0], xy_grid[:, 1])
        grid["zinc_ok"] = zinc_ok
        grid["zinc_ok_range"] = zinc_ok_range
    else:
        grid["zinc_ok"] = np.nan
        grid["zinc_ok_range"] = np.nan

    # Covariates
    paths_dict = {"SW_occurrence": config.SW_PATH, "AHN": config.AHN_PATH}
    grid = add_raster_covariates(grid, paths_dict)
    grid = ensure_ffreq(grid)
    cov_cols = ["SW_occurrence", "AHN", "ffreq", "dist"]
    cov_data = grid[cov_cols].copy()
    pipeline, pcs, pc_names = spc_transform(cov_data, n_components=6)
    for i, name in enumerate(pc_names):
        grid[name] = pcs[:, i]
    n_components = len(pc_names)

    # PCs at observation points
    from scipy.spatial import cKDTree
    tree = cKDTree(grid[["x", "y"]].values)
    _, idx_pts = tree.query(xy_obs, k=1)
    pcs_at_points = pcs[idx_pts, :]

    print("RFsp (covariates only)...")
    X_covs_train = pcs_at_points[:, :n_components]
    X_covs_pred = pcs[:, :n_components]
    rf_covs = fit_rfsp(X_covs_train, y)
    med_cov, _, _ = predict_rfsp(rf_covs, X_covs_pred)
    grid["zinc_rfd2"] = med_cov

    print("RFsp (covariates + buffers)...")
    X_hybrid_train = np.hstack([pcs_at_points[:, :n_components], dist_train])
    X_hybrid_pred = np.hstack([pcs[:, :n_components], dist_pred])
    rf_hybrid = fit_rfsp(X_hybrid_train, y)
    med_hybrid, _, _ = predict_rfsp(rf_hybrid, X_hybrid_pred)
    grid["zinc_rfd1"] = med_hybrid

    print("Universal Kriging...")
    uk = fit_uk(xy_obs[:, 0], xy_obs[:, 1], y, cov_obs=pcs_at_points[:, :n_components], y_log=True)
    zinc_uk, _ = predict_uk(uk, xy_grid[:, 0], xy_grid[:, 1], pcs[:, :n_components])
    if zinc_uk is not None:
        grid["zinc_UK"] = zinc_uk
    else:
        grid["zinc_UK"] = np.nan

    out_csv = config.OUTPUT_DIR / "meuse_grid_predictions_all.csv"
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
