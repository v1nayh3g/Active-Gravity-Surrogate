"""LOCKED evaluation harness for Active Gravity Surrogate.

Evaluates every surrogate arm (Active Learning, Random LHS, Particle GNN) on the
same 48-cluster blind test set using identical standardized RMSE, Gaussian NLL,
and 68% / 90% predictive interval coverage metrics.
"""

from __future__ import annotations
import numpy as np

from sim import N_PROFILE_BINS


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epi_std: np.ndarray | None = None,
    ale_std: np.ndarray | None = None,
) -> dict:
    """Compute physical & standardized profile metrics on the locked blind test set."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    # Split into mass profile (bins 0..7) and velocity dispersion profile (bins 8..15)
    err = y_pred - y_true
    rmse_mass = float(np.sqrt(np.mean(err[:, :N_PROFILE_BINS] ** 2)))
    rmse_vel = float(np.sqrt(np.mean(err[:, N_PROFILE_BINS:] ** 2)))

    # Scale-free standardized RMSE (normalized by test-set std per bin)
    col_std = np.maximum(np.std(y_true, axis=0), 1e-6)
    z_err = err / col_std[None, :]
    norm_rmse = float(np.sqrt(np.mean(z_err ** 2)))
    mae_norm = float(np.mean(np.abs(z_err)))

    ss_res = np.sum(err ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    r2_mean = float(np.mean(1.0 - ss_res / np.maximum(ss_tot, 1e-12)))

    out = {
        "norm_rmse": norm_rmse,
        "norm_mae": mae_norm,
        "rmse_log_mass": rmse_mass,
        "rmse_sigma_v_kms": rmse_vel,
        "r2_mean": r2_mean,
    }

    if epi_std is not None and ale_std is not None:
        tot_std = np.sqrt(np.asarray(epi_std, dtype=np.float64) ** 2 + np.asarray(ale_std, dtype=np.float64) ** 2)
        tot_std = np.maximum(tot_std, 1e-5)
        nll = float(np.mean(0.5 * ((err / tot_std) ** 2 + 2.0 * np.log(tot_std))))
        cov68 = float(np.mean(np.abs(err) <= 1.0 * tot_std))
        cov90 = float(np.mean(np.abs(err) <= 1.645 * tot_std))
        out.update({"gaussian_nll": nll, "cov68": cov68, "cov90": cov90})

    return out
