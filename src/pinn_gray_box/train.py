"""Windowed tensors, training loop and metric helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import torch

from .config import Config, TrainConfig
from .data import (
    FEATURES,
    REGIME_FEATURES,
    Standardizer,
    finite_difference_per_hour,
    regime_window_features,
)
from .model import PINNGrayBox
from .physics import PULL_SLOPE_ENVELOPE_GJ_PER_T


@dataclass
class Tensors:
    """Windowed, model-ready tensors for one split.

    ``x`` has shape ``(N, window_length, len(FEATURES))``.  Every other field is
    the value *at the last sample of its window*, so ``row_index`` maps each
    window back to its row in the split frame.
    """

    x: torch.Tensor
    y_q: torch.Tensor
    q_mw: torch.Tensor
    t_bath_c: torch.Tensor
    pull_tph: torch.Tensor
    p_b_mw: torch.Tensor
    t_years: torch.Tensor
    d_temp_dt: torch.Tensor
    row_index: torch.Tensor
    timestamps: pd.Series

    def __len__(self) -> int:
        return int(self.x.shape[0])

    @property
    def window_length(self) -> int:
        return int(self.x.shape[1])

    def subset(self, idx: torch.Tensor) -> "Tensors":
        return Tensors(
            x=self.x[idx],
            y_q=self.y_q[idx],
            q_mw=self.q_mw[idx],
            t_bath_c=self.t_bath_c[idx],
            pull_tph=self.pull_tph[idx],
            p_b_mw=self.p_b_mw[idx],
            t_years=self.t_years[idx],
            d_temp_dt=self.d_temp_dt[idx],
            row_index=self.row_index[idx],
            timestamps=self.timestamps.iloc[idx.numpy()].reset_index(drop=True),
        )

    def phys(self) -> dict[str, torch.Tensor]:
        """Last-step inputs in physical units (K/h for the temperature rate)."""
        return {
            "t_bath_c": self.t_bath_c,
            "pull_tph": self.pull_tph,
            "p_b_mw": self.p_b_mw,
            "t_years": self.t_years,
            "d_temp_dt": self.d_temp_dt,
        }


def make_windowed_tensors(
    df: pd.DataFrame,
    scaler: Standardizer,
    t0: pd.Timestamp,
    window_length: int = 24,
    stride: int = 1,
    regime_features: bool = False,
) -> Tensors:
    """Turn one split into sliding windows ``(N, window_length, features)``.

    Windows are built **inside the split only**: the first ``window_length - 1``
    samples of a split are warm-up and are not scored, so no window ever contains
    a sample from a previous split.

    With ``regime_features=True`` (v0.7.0) the three causal regime descriptors of
    ``data.regime_window_features`` are appended as constant channels, growing
    the last axis from ``len(FEATURES)`` to ``len(FEATURES) + len(REGIME_FEATURES)``.
    """
    if window_length < 1:
        raise ValueError("window_length must be >= 1")
    n = len(df)
    if n < window_length:
        raise ValueError(f"split has {n} rows, fewer than window_length={window_length}")

    x_all = scaler.transform(df, FEATURES).astype(np.float64)
    q = df["q_ng_mw"].to_numpy(dtype=np.float64)
    t_bath = df["t_bath_c"].to_numpy(dtype=np.float64)
    t_hours = df["t_hours"].to_numpy(dtype=np.float64)
    # Finite difference of the *measured* bath temperature, in K/h.
    d_temp_dt = finite_difference_per_hour(t_bath, t_hours)

    ends = np.arange(window_length - 1, n, stride, dtype=int)
    windows = np.lib.stride_tricks.sliding_window_view(x_all, window_length, axis=0)
    # sliding_window_view gives (n - W + 1, F, W): reorder to (N, W, F).
    x = np.ascontiguousarray(windows[ends - (window_length - 1)].transpose(0, 2, 1))
    if regime_features:
        regime = regime_window_features(
            df["p_b_mw"].to_numpy(dtype=np.float64),
            df["pull_tph"].to_numpy(dtype=np.float64),
            df["t_bath_c"].to_numpy(dtype=np.float64),
            window_length,
        )[ends - (window_length - 1)]
        # Broadcast over the window: the descriptor is a property of the whole
        # causal window, and only the last step's output is used.
        x = np.concatenate([x, np.repeat(regime[:, None, :], window_length, axis=1)], axis=2)

    def col(values: np.ndarray) -> torch.Tensor:
        return torch.tensor(values[ends], dtype=torch.float32)

    q_end = col(q)
    return Tensors(
        x=torch.tensor(x, dtype=torch.float32),
        y_q=(q_end - scaler.mean["q_ng_mw"]) / scaler.std["q_ng_mw"],
        q_mw=q_end,
        t_bath_c=col(t_bath),
        pull_tph=col(df["pull_tph"].to_numpy(dtype=np.float64)),
        p_b_mw=col(df["p_b_mw"].to_numpy(dtype=np.float64)),
        t_years=torch.tensor(
            (df["ts"].iloc[ends] - t0).dt.total_seconds().to_numpy() / (365.25 * 24 * 3600),
            dtype=torch.float32,
        ),
        d_temp_dt=col(d_temp_dt),
        row_index=torch.tensor(ends, dtype=torch.long),
        timestamps=df["ts"].iloc[ends].reset_index(drop=True),
    )


@dataclass
class EpochMetrics:
    loss_total: float
    loss_data: float
    loss_physics: float
    loss_bounds: float
    rmse_mw: float
    mae_mw: float
    physics_rmse_mw: float
    eta_c_mean: float
    q0_mw_mean: float
    h_u: float
    eta_c_slope: float
    q0_trend: float
    eta_el: float
    cp_mj_per_k: float
    implied_pull_slope_gj_per_t: float
    implied_slope_in_envelope: float
    selection_score: float

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        return {f"{prefix}{k}": float(v) for k, v in self.__dict__.items()}


def implied_slope(model: PINNGrayBox, t_median_c: float) -> tuple[float, float]:
    """``h_u / eta_c`` at the median bath temperature, in GJ/t, plus the flag."""
    eta = float(model.eta_c(torch.tensor([float(t_median_c)])).detach())
    slope = float(model.h_u.detach()) / eta / 1000.0
    lo, hi = PULL_SLOPE_ENVELOPE_GJ_PER_T
    return slope, float(lo <= slope <= hi)


def selection_score(
    rmse_mw: float,
    implied_slope_gj_per_t: float,
    *,
    penalty_mw: float = 0.5,
    envelope: tuple[float, float] = PULL_SLOPE_ENVELOPE_GJ_PER_T,
) -> float:
    """Multi-objective checkpoint score: accuracy plus physical plausibility.

    A checkpoint whose implied pull slope falls outside the literature envelope
    pays a fixed penalty in RMSE units, so it must beat an in-envelope checkpoint
    by more than ``penalty_mw`` to be selected.  With ``penalty_mw=0`` this is
    plain RMSE.
    """
    lo, hi = envelope
    inside = lo <= implied_slope_gj_per_t <= hi
    return float(rmse_mw + (0.0 if inside else penalty_mw))


def _forward_loss(
    model: PINNGrayBox, batch: Tensors, cfg: Config
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    out = model(batch.x, batch.phys())
    loss_data = torch.mean((out["q_hat_norm"] - batch.y_q) ** 2)
    q_std = model.q_std
    loss_physics = torch.mean((out["residual_mw"] / q_std) ** 2)
    loss_bounds = torch.mean(
        model.bounds(
            out["eta_c"], cfg.loss.eta_c_bounds, cfg.loss.h_u_bounds, cfg.loss.eta_el_bounds
        )
    )
    total = (
        loss_data
        + cfg.loss.lambda_physics * loss_physics
        + cfg.loss.lambda_bounds * loss_bounds
    )
    parts = {
        "loss_data": loss_data.detach(),
        "loss_physics": loss_physics.detach(),
        "loss_bounds": loss_bounds.detach(),
        "loss_total": total.detach(),
    }
    return total, {**parts, **{k: v.detach() for k, v in out.items()}}


@torch.no_grad()
def _regression_metrics(q_hat: torch.Tensor, q_true: torch.Tensor) -> tuple[float, float]:
    err = q_hat - q_true
    rmse = float(torch.sqrt(torch.mean(err**2)))
    mae = float(torch.mean(torch.abs(err)))
    return rmse, mae


def evaluate(model: PINNGrayBox, data: Tensors, cfg: Config, batch_size: int = 4096) -> EpochMetrics:
    """Full-split evaluation (mean loss + physical-unit errors)."""
    model.eval()
    n = len(data)
    sums = {k: 0.0 for k in ["total", "data", "physics", "bounds"]}
    q_hat_all, residual_all, eta_all, q0_all = [], [], [], []
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n))
        batch = data.subset(idx)
        _, parts = _forward_loss(model, batch, cfg)
        weight = len(idx) / n
        sums["total"] += float(parts["loss_total"]) * weight
        sums["data"] += float(parts["loss_data"]) * weight
        sums["physics"] += float(parts["loss_physics"]) * weight
        sums["bounds"] += float(parts["loss_bounds"]) * weight
        q_hat_all.append(parts["q_hat_mw"])
        residual_all.append(parts["residual_mw"])
        eta_all.append(parts["eta_c"])
        q0_all.append(parts["q0_mw"])

    q_hat = torch.cat(q_hat_all)
    residual = torch.cat(residual_all)
    eta_c = torch.cat(eta_all)
    q0 = torch.cat(q0_all)
    rmse, mae = _regression_metrics(q_hat, data.q_mw)
    slope, in_envelope = implied_slope(model, float(data.t_bath_c.median()))
    return EpochMetrics(
        loss_total=sums["total"],
        loss_data=sums["data"],
        loss_physics=sums["physics"],
        loss_bounds=sums["bounds"],
        rmse_mw=rmse,
        mae_mw=mae,
        physics_rmse_mw=float(torch.sqrt(torch.mean(residual**2))),
        eta_c_mean=float(eta_c.mean()),
        q0_mw_mean=float(q0.mean()),
        h_u=float(model.h_u.detach()),
        eta_c_slope=float(model.eta_c_slope.detach()),
        q0_trend=float(model.q0_trend.detach()),
        eta_el=float(model.eta_el.detach()),
        cp_mj_per_k=float(model.cp_value().detach()),
        implied_pull_slope_gj_per_t=slope,
        implied_slope_in_envelope=in_envelope,
        selection_score=selection_score(
            rmse, slope, penalty_mw=cfg.train.selection_envelope_penalty_mw
        ),
    )


def train(
    model: PINNGrayBox,
    train_data: Tensors,
    val_data: Tensors,
    cfg: Config,
    *,
    log_epoch: Callable[[int, dict[str, float], EpochMetrics], None] | None = None,
) -> tuple[dict[str, list[float]], dict[str, torch.Tensor], EpochMetrics]:
    """Fit the PINN and return (history, best_state, best_val_metrics)."""
    tc: TrainConfig = cfg.train
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)

    physics_names = {
        "eta_c_base",
        "eta_c_slope",
        "h_u",
        "q0_raw",
        "q0_trend",
        "eta_el",
        "cp",
    }
    net_params, physics_params = [], []
    for name, param in model.named_parameters():
        (physics_params if name in physics_names else net_params).append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": net_params, "lr": tc.learning_rate, "weight_decay": tc.weight_decay},
            {
                "params": physics_params,
                "lr": tc.learning_rate * tc.physics_lr_multiplier,
                "weight_decay": 0.0,
            },
        ],
        lr=tc.learning_rate,
        weight_decay=tc.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tc.epochs, eta_min=tc.learning_rate * tc.lr_min_frac
    )
    n = len(train_data)
    history: dict[str, list[float]] = {
        k: []
        for k in [
            "epoch",
            "loss_total",
            "loss_data",
            "loss_physics",
            "loss_bounds",
            "val_loss_total",
            "rmse_mw",
            "implied_pull_slope_gj_per_t",
            "selection_score",
            "cp_mj_per_k",
        ]
    }
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = evaluate(model, val_data, cfg)
    best_val_loss = best_val.loss_total

    def checkpoint_key(metrics: EpochMetrics) -> float:
        """Lower is better: validation loss, or the multi-objective score."""
        if tc.selection == "multiobjective":
            return metrics.selection_score
        return metrics.loss_total

    best_key = checkpoint_key(best_val)
    # The initial network is untrained; only callbacks from here on.
    generator = torch.Generator().manual_seed(tc.seed)

    for epoch in range(1, tc.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=generator)
        epoch_sums = {k: 0.0 for k in ["loss_total", "loss_data", "loss_physics", "loss_bounds"]}
        for start in range(0, n, tc.batch_size):
            idx = perm[start : start + tc.batch_size]
            batch = train_data.subset(idx)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = _forward_loss(model, batch, cfg)
            loss.backward()
            if tc.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            optimizer.step()
            weight = len(idx) / n
            for k in epoch_sums:
                epoch_sums[k] += float(parts[k]) * weight
        scheduler.step()

        if epoch % tc.eval_every == 0 or epoch == tc.epochs:
            val = evaluate(model, val_data, cfg)
            key = checkpoint_key(val)
            if key < best_key:
                best_key = key
                best_val_loss = val.loss_total
                best_val = val
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            history["epoch"].append(epoch)
            history["loss_total"].append(epoch_sums["loss_total"])
            history["loss_data"].append(epoch_sums["loss_data"])
            history["loss_physics"].append(epoch_sums["loss_physics"])
            history["loss_bounds"].append(epoch_sums["loss_bounds"])
            history["val_loss_total"].append(val.loss_total)
            history["rmse_mw"].append(val.rmse_mw)
            history["implied_pull_slope_gj_per_t"].append(val.implied_pull_slope_gj_per_t)
            history["selection_score"].append(val.selection_score)
            history["cp_mj_per_k"].append(val.cp_mj_per_k)
            if log_epoch is not None:
                log_epoch(epoch, epoch_sums, val)

    model.load_state_dict(best_state)
    return history, best_state, best_val
