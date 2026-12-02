"""Seed-ensemble uncertainty for the PINN (v0.7.0).

The model is deliberately small (~9k parameters), so the cheapest honest measure
of uncertainty is a *deep ensemble*: train the same configuration with several
seeds and use the spread of the members as the predictive uncertainty.  The
spread captures both the initialisation and the optimisation trajectory; it is not
a Bayesian posterior, and it does not include model-form error.

This module only contains the arithmetic (pure NumPy, no torch), so it can be
tested without training anything; ``cli.cmd_ensemble`` orchestrates the runs.
"""

from __future__ import annotations

import numpy as np

QUANTILES = (0.05, 0.95)


def ensemble_stats(predictions: np.ndarray) -> dict[str, np.ndarray]:
    """Mean, standard deviation and central 90 % interval of the members.

    ``predictions`` has shape ``(n_members, n_windows)``.
    """
    preds = np.asarray(predictions, dtype=np.float64)
    if preds.ndim != 2:
        raise ValueError(f"expected (n_members, n_windows), got {preds.shape}")
    if preds.shape[0] < 2:
        raise ValueError("an ensemble needs at least two members")
    lo, hi = np.quantile(preds, QUANTILES, axis=0)
    return {
        "mean": preds.mean(axis=0),
        "std": preds.std(axis=0, ddof=1),
        "lo90": lo,
        "hi90": hi,
    }


def interval_coverage(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Fraction of observations inside ``[lo, hi]``."""
    y = np.asarray(y_true, dtype=np.float64)
    inside = (y >= np.asarray(lo)) & (y <= np.asarray(hi))
    return float(inside.mean())


def mean_interval_width(lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean(np.asarray(hi) - np.asarray(lo)))


def crps_ensemble(y_true: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Per-sample CRPS of an ensemble (lower is better).

    ``CRPS = mean_i |x_i - y| - 0.5 * mean_ij |x_i - x_j|``; the second term is
    the ensemble spread, so a sharp but wrong ensemble is penalised twice.  With a
    handful of members the O(M^2) form is cheaper than the sorted-interval one.
    """
    y = np.asarray(y_true, dtype=np.float64)
    preds = np.asarray(predictions, dtype=np.float64)
    n_members = preds.shape[0]
    term_accuracy = np.mean(np.abs(preds - y[None, :]), axis=0)
    pairwise = np.abs(preds[:, None, :] - preds[None, :, :])
    term_spread = 0.5 * pairwise.mean(axis=(0, 1))
    return term_accuracy - term_spread


def ensemble_report(y_true: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    """Metrics of the ensemble mean, of the members and of the spread."""
    preds = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    stats = ensemble_stats(preds)
    mean_pred = stats["mean"]
    err = mean_pred - y
    member_rmse = [float(np.sqrt(np.mean((p - y) ** 2))) for p in preds]
    abs_err = np.abs(err)
    std = stats["std"]
    corr = float("nan")
    if std.std() > 0 and abs_err.std() > 0:
        corr = float(np.corrcoef(abs_err, std)[0, 1])
    return {
        "rmse_ensemble_mw": float(np.sqrt(np.mean(err**2))),
        "mae_ensemble_mw": float(np.mean(abs_err)),
        "bias_ensemble_mw": float(np.mean(err)),
        "rmse_member_mean_mw": float(np.mean(member_rmse)),
        "rmse_member_std_mw": float(np.std(member_rmse, ddof=1)) if len(member_rmse) > 1 else 0.0,
        "mean_predictive_std_mw": float(std.mean()),
        "coverage_90": interval_coverage(y, stats["lo90"], stats["hi90"]),
        "mean_interval_width_mw": mean_interval_width(stats["lo90"], stats["hi90"]),
        "crps_mw": float(np.mean(crps_ensemble(y, preds))),
        "corr_abs_error_vs_std": corr,
        "n_members": float(preds.shape[0]),
        "n_windows": float(preds.shape[1]),
    }


def parameter_summary(values: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """Mean/std of the identified parameters across ensemble members."""
    out: dict[str, dict[str, float]] = {}
    for name, series in values.items():
        arr = np.asarray(series, dtype=np.float64)
        out[name] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    return out
