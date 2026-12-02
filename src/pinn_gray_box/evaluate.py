"""Test-set evaluation, gray-box baseline and MLflow artifact generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import plots
from .config import Config
from .data import REGIME_FEATURES
from .model import PINNGrayBox
from .physics import PULL_SLOPE_ENVELOPE_GJ_PER_T  # noqa: F401  (re-exported: tests and callers use it)
from .train import Tensors, selection_score

__all__ = [
    "PULL_SLOPE_ENVELOPE_GJ_PER_T",
    "predict",
    "regression_metrics",
    "fit_graybox_baseline",
    "baseline_predict",
    "identified_parameters",
    "build_artifacts",
]


def predict(model: PINNGrayBox, data: Tensors, batch_size: int = 4096) -> dict[str, np.ndarray]:
    """Return physical-unit predictions plus the identified parameters, per window."""
    model.eval()
    n = len(data)
    q, residual, eta, q0, dtemp = [], [], [], [], []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idx = torch.arange(start, min(start + batch_size, n))
            batch = data.subset(idx)
            out = model(batch.x, batch.phys())
            q.append(out["q_hat_mw"])
            residual.append(out["residual_mw"])
            eta.append(out["eta_c"])
            q0.append(out["q0_mw"])
            dtemp.append(out["d_temp_dt"])
    return {
        "q_hat_mw": torch.cat(q).numpy(),
        "residual_mw": torch.cat(residual).numpy(),
        "eta_c": torch.cat(eta).numpy(),
        "q0_mw": torch.cat(q0).numpy(),
        "d_temp_dt": torch.cat(dtemp).numpy(),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "mape": float(np.mean(np.abs(err) / np.abs(y_true)) * 100.0),
    }


def fit_graybox_baseline(train_df: pd.DataFrame) -> dict[str, float]:
    """OLS identification of the article's Equation (param) on the training split.

    Q_NG = b0 + b1 * pull + b2 * P_B    (pull in t/h, power in MW)

    This is the linear gray-box model the article fitted on daily means.  It is
    the reference the PINN has to beat, and it gives the empirical pull slope
    that the article found attenuated relative to the theoretical envelope.
    """
    x = np.column_stack(
        [np.ones(len(train_df)), train_df["pull_tph"].to_numpy(), train_df["p_b_mw"].to_numpy()]
    )
    y = train_df["q_ng_mw"].to_numpy()
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return {
        "intercept_mw": float(coef[0]),
        "pull_slope_mw_per_tph": float(coef[1]),
        "boosting_slope": float(coef[2]),
    }


def baseline_predict(df: pd.DataFrame, coef: dict[str, float]) -> np.ndarray:
    return (
        coef["intercept_mw"]
        + coef["pull_slope_mw_per_tph"] * df["pull_tph"].to_numpy()
        + coef["boosting_slope"] * df["p_b_mw"].to_numpy()
    )


def identified_parameters(model: PINNGrayBox, t_median_c: float) -> dict[str, float]:
    """Report the physics parameters and the implied pull slope."""
    eta_at_median = float(model.eta_c(torch.tensor([float(t_median_c)])).detach())
    h_u = float(model.h_u.detach())
    implied_slope = h_u / eta_at_median / 1000.0  # MJ/t -> GJ/t
    lo, hi = PULL_SLOPE_ENVELOPE_GJ_PER_T
    return {
        "eta_c_at_median_bath": eta_at_median,
        "eta_c_intercept": float(model.eta_c_base.detach()),
        "eta_c_slope_per_100k": float(model.eta_c_slope.detach()),
        "h_u_mj_per_t": h_u,
        "q0_mw": float(torch.nn.functional.softplus(model.q0_raw).detach()),
        "q0_trend_mw_per_year": float(model.q0_trend.detach()),
        "eta_el": float(model.eta_el.detach()),
        "cp_mj_per_k": float(model.cp_value().detach()),
        "cp_identified": float(model.identify_cp),
        "implied_pull_slope_gj_per_t": implied_slope,
        "implied_slope_in_envelope": float(lo <= implied_slope <= hi),
        "envelope_lo_gj_per_t": lo,
        "envelope_hi_gj_per_t": hi,
    }


def build_artifacts(
    model: PINNGrayBox,
    splits: dict[str, Tensors],
    frames: dict[str, pd.DataFrame],
    cfg: Config,
    history: dict[str, list[float]],
    out_dir: Path,
    row_index: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Write every figure/summary of a run and return the metrics to log.

    ``row_index`` maps each window to its source row in ``frames[split]``; the
    splits themselves already carry it (``Tensors.row_index``), so it is only a
    convenience for callers that reorder windows.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, float] = {}
    preds: dict[str, dict[str, np.ndarray]] = {}
    scored: dict[str, pd.DataFrame] = {}

    for split in ("train", "val", "test"):
        data = splits[split]
        idx = np.asarray(data.row_index.numpy())
        frame = frames[split].iloc[idx].reset_index(drop=True)
        scored[split] = frame
        preds[split] = predict(model, data)
        stats = regression_metrics(data.q_mw.numpy(), preds[split]["q_hat_mw"])
        for key, value in stats.items():
            metrics[f"{split}_{key}_mw"] = value
        metrics[f"{split}_physics_rmse_mw"] = float(np.sqrt(np.mean(preds[split]["residual_mw"] ** 2)))
        metrics[f"{split}_eta_c_mean"] = float(preds[split]["eta_c"].mean())
        metrics[f"{split}_q0_mw_mean"] = float(preds[split]["q0_mw"].mean())
        metrics[f"{split}_n_windows"] = float(len(data))

    # --- baseline on the same rows -----------------------------------------
    coef = fit_graybox_baseline(frames["train"])
    for split in ("train", "val", "test"):
        base = baseline_predict(scored[split], coef)
        stats = regression_metrics(scored[split]["q_ng_mw"].to_numpy(), base)
        for key, value in stats.items():
            metrics[f"{split}_baseline_{key}_mw"] = value
    metrics["baseline_intercept_mw"] = coef["intercept_mw"]
    metrics["baseline_pull_slope_gj_per_t"] = coef["pull_slope_mw_per_tph"] * 3.6
    metrics["baseline_boosting_slope"] = coef["boosting_slope"]
    metrics["test_rmse_improvement_vs_baseline_pct"] = float(
        100.0 * (1.0 - metrics["test_rmse_mw"] / metrics["test_baseline_rmse_mw"])
    )
    # --- identified physics -------------------------------------------------
    t_median = float(frames["train"]["t_bath_c"].median())
    params = identified_parameters(model, t_median)
    metrics.update({k: v for k, v in params.items()})
    # Multi-objective selection score of each split: RMSE plus a penalty when the
    # implied pull slope leaves the physical envelope (needs the slope above).
    for split in ("train", "val", "test"):
        metrics[f"{split}_selection_score_mw"] = selection_score(
            metrics[f"{split}_rmse_mw"],
            metrics["implied_pull_slope_gj_per_t"],
            penalty_mw=cfg.train.selection_envelope_penalty_mw,
        )
    (out_dir / "identified_parameters.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    test_frame = scored["test"]
    summary = {
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
        "architecture": {
            "backbone": cfg.model.backbone,
            "window_length": cfg.data.window_length,
            "window_stride": cfg.data.window_stride,
            "input_features": "base+regime" if cfg.data.regime_features else "base",
            "regime_features": list(REGIME_FEATURES) if cfg.data.regime_features else [],
            "cp_identified": bool(cfg.model.identify_cp),
            "checkpoint_selection": cfg.train.selection,
            "physics_derivative": "finite_difference_of_measured_t_bath",
        },
        "graybox_baseline_coefficients": coef,
        "identified_parameters": params,
        "best_epoch": history["epoch"][int(np.argmin(history["val_loss_total"]))] if history["epoch"] else None,
        "config": cfg.to_dict(),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # --- figures ------------------------------------------------------------
    if len(history.get("epoch", [])) > 1:
        plots.loss_curves(history, out_dir / "loss_curves.png")
    test_ts = splits["test"].timestamps
    plots.prediction_series(
        test_ts,
        test_frame["q_ng_mw"].to_numpy(),
        preds["test"]["q_hat_mw"],
        out_dir / "prediction_vs_measured_test.png",
        "Test window: PINN natural gas power vs. measured",
    )
    plots.residual_distribution(
        test_frame["q_ng_mw"].to_numpy() - preds["test"]["q_hat_mw"], out_dir / "residuals_test.png"
    )
    plots.parity_plot(
        test_frame["q_ng_mw"].to_numpy(), preds["test"]["q_hat_mw"], out_dir / "parity_test.png"
    )
    plots.parameter_sensitivity(
        splits["test"].t_bath_c.numpy(),
        preds["test"]["eta_c"],
        splits["test"].t_years.numpy(),
        preds["test"]["q0_mw"],
        out_dir / "physical_parameters_sensitivity.png",
    )

    # Full prediction table, useful for downstream analysis.
    table = pd.DataFrame(
        {
            "ts": test_ts,
            "q_measured_mw": test_frame["q_ng_mw"].to_numpy(),
            "q_pinn_mw": preds["test"]["q_hat_mw"],
            "q_baseline_mw": baseline_predict(test_frame, coef),
            "residual_mw": preds["test"]["residual_mw"],
            "eta_c": preds["test"]["eta_c"],
            "q0_mw": preds["test"]["q0_mw"],
            "t_bath_measured_c": splits["test"].t_bath_c.numpy(),
            "t_crown_measured_c": test_frame["t_crown_c"].to_numpy(),
            "pull_tph": test_frame["pull_tph"].to_numpy(),
            "p_b_mw": test_frame["p_b_mw"].to_numpy(),
            "boost_on": (test_frame["p_b_mw"].to_numpy() > 0.5).astype(int),
            "d_temp_dt_measured_k_per_h": preds["test"]["d_temp_dt"],
        }
    )
    table.to_csv(out_dir / "test_predictions.csv", index=False)
    return metrics
