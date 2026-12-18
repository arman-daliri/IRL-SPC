"""
metrics.py - the evaluation metrics of the IRL-SPC paper (Eqs. 1-5).

Raw metrics (MAE, RMSE, R2, MAPE) are always computed on held-out /
pooled out-of-fold test predictions, never on training data (enforced
by how the step scripts call this module).

The normalized versions follow the paper exactly:
    MAE_n  = exp(-MAE  / C_MAE)                                   (Eq. 1)
    RMSE_n = exp(-RMSE / C_RMSE)                                  (Eq. 2)
    R2_n   = min(1, max(0, ((1 - SSres/SStot) + 1) / 2))          (Eq. 3)
    MAPE_n = exp(-MAPE% / C_MAPE)                                 (Eq. 4)
    HRL    = (MAE_n + RMSE_n + R2_n + MAPE_n) / 4                 (Eq. 5)

C_MAE, C_RMSE, C_MAPE are per-target constants fixed in Step 1 (raw MAE,
RMSE and MAPE of a predict-the-mean model on the filtered dataset).
Higher HRL = better.
"""

import numpy as np


def mae(y_true, y_pred):
    """Raw Mean Absolute Error (inner term of Eq. 1)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    """Raw Root Mean Squared Error (inner term of Eq. 2). Population version
    (divides by N, ddof=0), matching the paper's formula."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _ssres_sstot(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ssres = float(np.sum((y_true - y_pred) ** 2))
    sstot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return ssres, sstot


def r2_raw(y_true, y_pred):
    """Standard coefficient of determination R^2 = 1 - SSres/SStot
    (this is the 'raw R2' we report; Eq. 3 uses it for normalization).
    Edge case: if all true values are identical, R^2 is undefined; we return
    1.0 for a perfect prediction and 0.0 otherwise."""
    ssres, sstot = _ssres_sstot(y_true, y_pred)
    if sstot == 0.0:
        return 1.0 if ssres == 0.0 else 0.0
    return float(1.0 - ssres / sstot)


def mape_pct(y_true, y_pred, eps=1e-8):
    """Raw MAPE in percent (inner term of Eq. 4), with the small positive
    constant eps added to the denominator to avoid division by zero:
        MAPE% = (100/N) * sum | (y - yhat) / (y + eps) |
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    return float((100.0 / n) * np.sum(np.abs((y_true - y_pred) / (y_true + eps))))


def norm_exp(raw_value, const):
    """The paper's exponential normalization: exp(-raw / C)."""
    const = float(const)
    if not const > 0:
        raise ValueError(
            "Normalization constant must be > 0 (got {}). A constant target or "
            "an empty dataset makes normalization impossible - report this."
            .format(const))
    return float(np.exp(-float(raw_value) / const))


def r2_norm(r2_usual):
    """Eq. 3: min(1, max(0, ((1 - SSres/SStot) + 1) / 2)).
    Takes the standard R^2 (= 1 - SSres/SStot) as input."""
    return float(min(1.0, max(0.0, (float(r2_usual) + 1.0) / 2.0)))


def evaluate(y_true, y_pred, C, eps=1e-8):
    """Compute ALL raw + normalized metrics and HRL for one prediction vector.

    Parameters
    ----------
    y_true, y_pred : arrays of true and predicted values (held-out data only).
    C : dict with keys 'C_MAE', 'C_RMSE', 'C_MAPE' (fixed per target in Step 1).
    eps : small constant in the MAPE denominator (Eq. 4).

    Returns a flat dict:
        MAE, RMSE, R2, MAPE            raw metrics (MAPE in %)
        MAE_n, RMSE_n, R2_n, MAPE_n    normalized metrics (higher = better)
        HRL                            composite score, Eq. 5
    """
    raw_mae = mae(y_true, y_pred)
    raw_rmse = rmse(y_true, y_pred)
    raw_r2 = r2_raw(y_true, y_pred)
    raw_mape = mape_pct(y_true, y_pred, eps=eps)

    mae_n = norm_exp(raw_mae, C["C_MAE"])
    rmse_n = norm_exp(raw_rmse, C["C_RMSE"])
    r2_n = r2_norm(raw_r2)
    mape_n = norm_exp(raw_mape, C["C_MAPE"])

    hrl = (mae_n + rmse_n + r2_n + mape_n) / 4.0
    return {"MAE": raw_mae, "RMSE": raw_rmse, "R2": raw_r2, "MAPE": raw_mape,
            "MAE_n": mae_n, "RMSE_n": rmse_n, "R2_n": r2_n, "MAPE_n": mape_n,
            "HRL": float(hrl)}
