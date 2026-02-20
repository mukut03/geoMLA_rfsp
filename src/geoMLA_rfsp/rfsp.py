"""Quantile regression forest for RFsp (buffer distances and/or covariates)."""
import numpy as np
from . import config

try:
    from quantile_forest import RandomForestQuantileRegressor
    HAS_QUANTILE_FOREST = True
except ImportError:
    try:
        from sklearn_quantile import RandomForestQuantileRegressor
        HAS_QUANTILE_FOREST = True
    except ImportError:
        HAS_QUANTILE_FOREST = False

from sklearn.ensemble import RandomForestRegressor


def fit_rfsp(
    X_train: np.ndarray,
    y: np.ndarray,
    quantiles=None,
    n_estimators: int = 150,
    random_state: int = 1,
):
    """
    Fit quantile regression forest. X_train: (n_obs, n_features) e.g. buffer distances or buffers+PCs.
    Returns fitted model (QuantileForest or RandomForestRegressor fallback).
    """
    quantiles = quantiles or config.QUANTILES
    y = np.asarray(y, dtype=np.float64)
    if HAS_QUANTILE_FOREST:
        model = RandomForestQuantileRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            oob_score=True,
        )
        model.fit(X_train, y)
        return model
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        oob_score=True,
    )
    model.fit(X_train, y)
    model._use_quantile_fallback = True
    model._quantiles = quantiles
    return model


def predict_rfsp(model, X_pred: np.ndarray, quantiles=None):
    """
    Predict median and optional quantile range. Returns (median, lower, upper) or (median,) if no quantiles.
    For fallback RF, lower/upper are derived from tree predictions.
    """
    quantiles = quantiles or getattr(model, "_quantiles", None) or config.QUANTILES
    if getattr(model, "_use_quantile_fallback", False):
        preds_all = np.array([tree.predict(X_pred) for tree in model.estimators_])
        q_arr = np.percentile(preds_all, [q * 100 for q in quantiles], axis=0).T
        median = q_arr[:, 1]
        lower = q_arr[:, 0]
        upper = q_arr[:, 2]
        return median, lower, upper
    q_arr = model.predict(X_pred, quantiles=quantiles)
    if q_arr.ndim == 1:
        return q_arr, None, None
    median = q_arr[:, 1]
    lower = q_arr[:, 0]
    upper = q_arr[:, 2]
    return median, lower, upper
