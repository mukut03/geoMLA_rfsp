"""Buffer distance features (RFsp-style): distance from each location to all observation points."""
import numpy as np
from sklearn.metrics import pairwise_distances


def build_buffer_distance_features(xy_obs: np.ndarray, xy_pred: np.ndarray):
    """
    Compute distance matrices for training and prediction.
    xy_obs: (n_obs, 2), xy_pred: (n_pred, 2).
    Returns (dist_train, dist_pred) where dist_train is (n_obs, n_obs), dist_pred is (n_pred, n_obs).
    """
    xy_obs = np.asarray(xy_obs, dtype=np.float64)
    xy_pred = np.asarray(xy_pred, dtype=np.float64)
    dist_train = pairwise_distances(xy_obs, xy_obs, metric="euclidean")
    dist_pred = pairwise_distances(xy_pred, xy_obs, metric="euclidean")
    return dist_train, dist_pred
