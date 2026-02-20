"""Covariate loading and SPC (PCA) transformation (GSIF::spc analogue)."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from . import config
from .data_io import sample_raster_at_points


def add_raster_covariates(grid: pd.DataFrame, paths_dict: dict) -> pd.DataFrame:
    """
    Add columns to grid by sampling rasters at grid (x, y). paths_dict: {column_name: raster_path}.
    If a path does not exist, that column is filled with NaN.
    """
    grid = grid.copy()
    for col, path in paths_dict.items():
        grid[col] = sample_raster_at_points(path, grid["x"], grid["y"])
    return grid


def ensure_ffreq(grid: pd.DataFrame) -> pd.DataFrame:
    """If 'ffreq' not in grid, add column with default 1."""
    if "ffreq" not in grid.columns:
        grid = grid.copy()
        grid["ffreq"] = 1
    return grid


def spc_transform(
    cov_data: pd.DataFrame,
    n_components: int = 6,
    impute: bool = True,
):
    """
    SPC-style transform: one-hot encode categoricals, impute, scale, PCA.
    cov_data: DataFrame with columns to transform (e.g. SW_occurrence, AHN, ffreq, dist).
    Returns (pipeline_dict, transformed_matrix, pc_column_names) where pipeline_dict has
    'imputer', 'scaler', 'pca' and optionally 'n_components' for use at prediction.
    """
    cov_data = cov_data.copy()
    # One-hot encode ffreq if present and categorical
    if "ffreq" in cov_data.columns:
        if cov_data["ffreq"].dtype == object or cov_data["ffreq"].dtype.name == "category":
            dummies = pd.get_dummies(cov_data["ffreq"], prefix="ffreq")
        else:
            dummies = pd.get_dummies(cov_data["ffreq"].astype(str), prefix="ffreq")
        cov_data = pd.concat([cov_data.drop("ffreq", axis=1), dummies], axis=1)
    cols = list(cov_data.columns)
    X = cov_data.values.astype(float)
    pipeline = {}
    if impute:
        imputer = SimpleImputer(strategy="mean")
        X = imputer.fit_transform(X)
        pipeline["imputer"] = imputer
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    pipeline["scaler"] = scaler
    n_components = min(n_components, X.shape[1])
    pca = PCA(n_components=n_components)
    X_pc = pca.fit_transform(X)
    pipeline["pca"] = pca
    pipeline["n_components"] = n_components
    pc_names = [f"PC{i+1}" for i in range(n_components)]
    return pipeline, X_pc, pc_names


def transform_with_pipeline(pipeline: dict, cov_data: pd.DataFrame) -> np.ndarray:
    """Apply fitted imputer/scaler/pca to new cov_data (e.g. at points)."""
    cov_data = cov_data.copy()
    if "ffreq" in cov_data.columns:
        if cov_data["ffreq"].dtype == object or cov_data["ffreq"].dtype.name == "category":
            dummies = pd.get_dummies(cov_data["ffreq"], prefix="ffreq")
        else:
            dummies = pd.get_dummies(cov_data["ffreq"].astype(str), prefix="ffreq")
        cov_data = pd.concat([cov_data.drop("ffreq", axis=1), dummies], axis=1)
    X = cov_data.values.astype(float)
    if "imputer" in pipeline:
        X = pipeline["imputer"].transform(X)
    X = pipeline["scaler"].transform(X)
    n_components = pipeline["n_components"]
    X_pc = pipeline["pca"].transform(X)[:, :n_components]
    return X_pc
