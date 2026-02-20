"""Ordinary and Universal Kriging (pykrige)."""
import numpy as np

try:
    from pykrige.ok import OrdinaryKriging
    from pykrige.uk import UniversalKriging
    HAS_PYKRIGE = True
except ImportError:
    HAS_PYKRIGE = False

from . import config


def fit_ok(x: np.ndarray, y: np.ndarray, z: np.ndarray, variogram_model: str = "exponential", y_log: bool = True):
    """
    Fit Ordinary Kriging. x, y: coordinates; z: target. If y_log=True, fit on log1p(z).
    Returns fitted OK object or None if pykrige not available.
    """
    if not HAS_PYKRIGE:
        return None
    z_use = np.log1p(z) if y_log else np.asarray(z, dtype=float)
    ok = OrdinaryKriging(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        z_use,
        variogram_model=variogram_model,
        verbose=False,
        enable_plotting=False,
    )
    ok._y_log = y_log
    return ok


def predict_ok(ok_model, x_pred: np.ndarray, y_pred: np.ndarray):
    """
    Predict mean and std at (x_pred, y_pred). If model was fitted on log scale, back-transform.
    Returns (mean, std) or (None, None) if model is None.
    """
    if ok_model is None:
        return None, None
    x_pred = np.asarray(x_pred)
    y_pred = np.asarray(y_pred)
    mean_log, var_log = ok_model.execute("points", x_pred, y_pred)
    mean_log = np.asarray(mean_log)
    var_log = np.asarray(var_log)
    if getattr(ok_model, "_y_log", True):
        # Lognormal back-transform
        mean_orig = np.expm1(mean_log + var_log / 2)
        std_orig = np.sqrt(np.expm1(var_log) * np.exp(2 * mean_log + var_log))
        return mean_orig, std_orig
    return mean_log, np.sqrt(var_log)


def fit_uk(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    cov_obs: np.ndarray,
    variogram_model: str = "exponential",
    y_log: bool = True,
):
    """
    Fit Universal Kriging with covariates at observation points. cov_obs: (n_obs, n_cov).
    Returns fitted UK object or None.
    """
    if not HAS_PYKRIGE:
        return None
    z_use = np.log1p(z) if y_log else np.asarray(z, dtype=float)
    # UK with trend from covariates
    uk = UniversalKriging(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        z_use,
        variogram_model=variogram_model,
        verbose=False,
        enable_plotting=False,
    )
    uk._y_log = y_log
    uk._cov_obs = np.asarray(cov_obs)
    return uk


def predict_uk(uk_model, x_pred: np.ndarray, y_pred: np.ndarray, cov_pred: np.ndarray):
    """
    Predict with UK at (x_pred, y_pred) with covariates cov_pred. cov_pred: (n_pred, n_cov).
    Uses residual kriging (regress z on cov_obs, krige residuals, add trend at pred).
    Returns (mean, std) or (None, None) on error or if model is None.
    """
    if uk_model is None:
        return None, None
    try:
        from sklearn.linear_model import LinearRegression
        x_pred = np.asarray(x_pred)
        y_pred = np.asarray(y_pred)
        cov_pred = np.asarray(cov_pred)
        z_vals = getattr(uk_model, "Z", getattr(uk_model, "z", None))
        z_use = np.log1p(z_vals) if getattr(uk_model, "_y_log", True) else z_vals
        cov_obs = uk_model._cov_obs
        lr = LinearRegression().fit(cov_obs, z_use)
        res_obs = z_use - lr.predict(cov_obs)
        x_obs = np.asarray(getattr(uk_model, "x", getattr(uk_model, "X", None))).ravel()
        y_obs = np.asarray(getattr(uk_model, "y", getattr(uk_model, "Y", None))).ravel()
        if x_obs.size == 0 or res_obs.size == 0:
            return None, None
        ok_res = OrdinaryKriging(
            x_obs, y_obs, res_obs,
            variogram_model=uk_model.variogram_model,
            verbose=False, enable_plotting=False,
        )
        res_pred, res_var = ok_res.execute("points", x_pred, y_pred)
        res_pred = np.asarray(res_pred)
        res_var = np.asarray(res_var)
        trend_pred = lr.predict(cov_pred)
        mean_log = trend_pred + res_pred
        if getattr(uk_model, "_y_log", True):
            mean_orig = np.expm1(mean_log + res_var / 2)
            std_orig = np.sqrt(np.expm1(res_var) * np.exp(2 * mean_log + res_var))
            return mean_orig, std_orig
        return mean_log, np.sqrt(res_var)
    except Exception:
        return None, None
