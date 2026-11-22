"""Figures logged to MLflow: convergence, fit, residuals and parameter sensitivity."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {
    "measured": "#1f3b57",
    "predicted": "#c2410c",
    "physics": "#0f766e",
    "grid": "#d6d3d1",
}


def _style(ax) -> None:
    ax.grid(color=COLORS["grid"], linewidth=0.6, alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def loss_curves(history: dict[str, list[float]], path: Path) -> None:
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(epochs, history["loss_data"], label="data", color=COLORS["measured"])
    ax.plot(epochs, history["loss_physics"], label="physics", color=COLORS["physics"])
    ax.plot(epochs, history["loss_bounds"], label="bounds", color="#7c3aed")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (normalised)")
    ax.set_title("Loss components")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(epochs, history["val_loss_total"], label="validation total", color=COLORS["predicted"])
    ax2 = ax.twinx()
    ax2.plot(epochs, history["rmse_mw"], label="validation RMSE", color=COLORS["measured"], linestyle="--")
    ax2.set_ylabel("RMSE Q_NG (MW)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.set_title("Convergence")
    ax.legend(frameon=False, loc="upper right")
    ax2.legend(frameon=False, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def prediction_series(ts, y_true, y_pred, path: Path, title: str, max_points: int = 3000) -> None:
    ts = np.asarray(ts)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(ts) > max_points:  # evenly thin the series for readability
        idx = np.linspace(0, len(ts) - 1, max_points).astype(int)
        ts, y_true, y_pred = ts[idx], y_true[idx], y_pred[idx]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(ts, y_true, color=COLORS["measured"], linewidth=1.1, label="measured Q_NG")
    ax.plot(ts, y_pred, color=COLORS["predicted"], linewidth=1.1, alpha=0.85, label="PINN Q_NG")
    ax.set_ylabel("natural gas power (MW)")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parity_plot(y_true, y_pred, path: Path, label: str = "PINN") -> None:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.scatter(y_true, y_pred, s=6, alpha=0.3, color=COLORS["predicted"], edgecolors="none")
    ax.plot([lo, hi], [lo, hi], color=COLORS["measured"], linewidth=1, label="1:1")
    ax.set_xlabel("measured Q_NG (MW)")
    ax.set_ylabel(f"{label} Q_NG (MW)")
    ax.set_title("Test-set parity")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def residual_distribution(residuals, path: Path) -> None:
    residuals = np.asarray(residuals)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].hist(residuals, bins=60, color=COLORS["measured"], alpha=0.85)
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Q_NG residual (MW)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Residual distribution")
    axes[1].scatter(range(len(residuals)), residuals, s=4, alpha=0.35, color=COLORS["predicted"], edgecolors="none")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("test sample")
    axes[1].set_ylabel("residual (MW)")
    axes[1].set_title("Residuals over the test window")
    for ax in axes:
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parameter_sensitivity(t_bath_c, eta_c, t_years, q0_mw, path: Path) -> None:
    """Sensitivity map of the identified physics parameters."""
    t_bath_c = np.asarray(t_bath_c)
    eta_c = np.asarray(eta_c)
    t_years = np.asarray(t_years)
    q0_mw = np.asarray(q0_mw)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    order = np.argsort(t_bath_c)
    ax = axes[0]
    ax.scatter(t_bath_c, eta_c, s=5, alpha=0.25, color=COLORS["physics"], edgecolors="none")
    # Binned mean: the identifiable trend, free of the scatter.
    bins = np.linspace(np.percentile(t_bath_c, 1), np.percentile(t_bath_c, 99), 12)
    which = np.digitize(t_bath_c, bins)
    centres, means = [], []
    for b in range(1, len(bins)):
        mask = which == b
        if mask.sum() > 5:
            centres.append(t_bath_c[mask].mean())
            means.append(eta_c[mask].mean())
    ax.plot(centres, means, color=COLORS["predicted"], linewidth=1.8, label="binned mean")
    ax.set_xlabel("bath temperature (degC)")
    ax.set_ylabel("eta_c (-)")
    ax.set_title("Identified combustion efficiency eta_c(T)")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.scatter(t_years, q0_mw, s=5, alpha=0.25, color=COLORS["measured"], edgecolors="none")
    ax.plot(np.sort(t_years), np.sort(q0_mw), color=COLORS["predicted"], linewidth=1.2)
    ax.set_xlabel("years since window start")
    ax.set_ylabel("Q_0 (MW)")
    ax.set_title("Identified structural losses Q_0(t)")
    for ax in axes:
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
