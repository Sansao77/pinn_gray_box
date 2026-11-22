"""Tensors, training loop and metric helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import torch

from .config import Config, TrainConfig
from .data import FEATURES, TARGETS, Standardizer
from .model import PINNGrayBox


@dataclass
class Tensors:
    """Model-ready tensors for one split."""

    x: torch.Tensor
    y_q: torch.Tensor
    y_t: torch.Tensor
    t_bath_c: torch.Tensor
    pull_tph: torch.Tensor
    p_b_mw: torch.Tensor
    t_years: torch.Tensor
    q_mw: torch.Tensor
    timestamps: pd.Series

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def subset(self, idx: torch.Tensor) -> "Tensors":
        return Tensors(
            x=self.x[idx],
            y_q=self.y_q[idx],
            y_t=self.y_t[idx],
            t_bath_c=self.t_bath_c[idx],
            pull_tph=self.pull_tph[idx],
            p_b_mw=self.p_b_mw[idx],
            t_years=self.t_years[idx],
            q_mw=self.q_mw[idx],
            timestamps=self.timestamps.iloc[idx.numpy()].reset_index(drop=True),
        )

    def phys(self, t_scale_h: float) -> dict[str, torch.Tensor]:
        return {
            "t_bath_c": self.t_bath_c,
            "pull_tph": self.pull_tph,
            "p_b_mw": self.p_b_mw,
            "t_years": self.t_years,
            "t_scale_h": torch.tensor(t_scale_h, dtype=torch.float32),
        }


def make_tensors(df: pd.DataFrame, scaler: Standardizer, t0: pd.Timestamp) -> Tensors:
    x = torch.tensor(scaler.transform(df, FEATURES), dtype=torch.float32)
    q = torch.tensor(df["q_ng_mw"].to_numpy(dtype=np.float64), dtype=torch.float32)
    t_bath = torch.tensor(df["t_bath_c"].to_numpy(dtype=np.float64), dtype=torch.float32)
    return Tensors(
        x=x,
        y_q=(q - scaler.mean["q_ng_mw"]) / scaler.std["q_ng_mw"],
        y_t=(t_bath - scaler.mean["t_bath_c"]) / scaler.std["t_bath_c"],
        t_bath_c=t_bath,
        pull_tph=torch.tensor(df["pull_tph"].to_numpy(dtype=np.float64), dtype=torch.float32),
        p_b_mw=torch.tensor(df["p_b_mw"].to_numpy(dtype=np.float64), dtype=torch.float32),
        t_years=torch.tensor(
            (df["ts"] - t0).dt.total_seconds().to_numpy() / (365.25 * 24 * 3600), dtype=torch.float32
        ),
        q_mw=q,
        timestamps=df["ts"].reset_index(drop=True),
    )


@dataclass
class EpochMetrics:
    loss_total: float
    loss_data: float
    loss_physics: float
    loss_bounds: float
    rmse_mw: float
    mae_mw: float
    rmse_temp_c: float
    physics_rmse_mw: float
    eta_c_mean: float
    q0_mw_mean: float
    h_u: float
    eta_c_slope: float
    q0_trend: float

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        return {f"{prefix}{k}": float(v) for k, v in self.__dict__.items()}


def _forward_loss(
    model: PINNGrayBox, batch: Tensors, cfg: Config, t_scale_h: float, need_grad: bool
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    out = model(batch.x, batch.phys(t_scale_h), t_hours=batch.x[:, 0], need_grad=need_grad)
    loss_data = torch.mean((out["q_hat_norm"] - batch.y_q) ** 2)
    loss_temp = torch.mean((out["t_hat_norm"] - batch.y_t) ** 2)
    q_std = model.q_std
    loss_physics = torch.mean((out["residual_mw"] / q_std) ** 2)
    loss_bounds = torch.mean(model.bounds(out["eta_c"], cfg.loss.eta_c_bounds, cfg.loss.h_u_bounds))
    total = (
        loss_data
        + cfg.loss.lambda_temp * loss_temp
        + cfg.loss.lambda_physics * loss_physics
        + cfg.loss.lambda_bounds * loss_bounds
    )
    parts = {
        "loss_data": loss_data.detach(),
        "loss_temp": loss_temp.detach(),
        "loss_physics": loss_physics.detach(),
        "loss_bounds": loss_bounds.detach(),
        "loss_total": total.detach(),
    }
    return total, {**parts, **{k: v.detach() for k, v in out.items()}}


@torch.no_grad()
def _regression_metrics(q_hat: torch.Tensor, q_true: torch.Tensor, t_hat: torch.Tensor, t_true: torch.Tensor):
    err = q_hat - q_true
    rmse = float(torch.sqrt(torch.mean(err**2)))
    mae = float(torch.mean(torch.abs(err)))
    rmse_t = float(torch.sqrt(torch.mean((t_hat - t_true) ** 2)))
    return rmse, mae, rmse_t


def evaluate(model: PINNGrayBox, data: Tensors, cfg: Config, t_scale_h: float, batch_size: int = 4096) -> EpochMetrics:
    """Full-split evaluation (mean loss + physical-unit errors)."""
    model.eval()
    n = len(data)
    sums = {k: 0.0 for k in ["total", "data", "physics", "bounds", "temp"]}
    q_hat_all, t_hat_all, residual_all, eta_all, q0_all = [], [], [], [], []
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n))
        batch = data.subset(idx)
        _, parts = _forward_loss(model, batch, cfg, t_scale_h, need_grad=True)
        weight = len(idx) / n
        sums["total"] += float(parts["loss_total"]) * weight
        sums["data"] += float(parts["loss_data"]) * weight
        sums["physics"] += float(parts["loss_physics"]) * weight
        sums["bounds"] += float(parts["loss_bounds"]) * weight
        sums["temp"] += float(parts["loss_temp"]) * weight
        q_hat_all.append(parts["q_hat_mw"])
        t_hat_all.append(parts["t_hat_c"])
        residual_all.append(parts["residual_mw"])
        eta_all.append(parts["eta_c"])
        q0_all.append(parts["q0_mw"])

    q_hat = torch.cat(q_hat_all)
    t_hat = torch.cat(t_hat_all)
    residual = torch.cat(residual_all)
    eta_c = torch.cat(eta_all)
    q0 = torch.cat(q0_all)
    rmse, mae, rmse_t = _regression_metrics(q_hat, data.q_mw, t_hat, data.t_bath_c)
    return EpochMetrics(
        loss_total=sums["total"],
        loss_data=sums["data"],
        loss_physics=sums["physics"],
        loss_bounds=sums["bounds"],
        rmse_mw=rmse,
        mae_mw=mae,
        rmse_temp_c=rmse_t,
        physics_rmse_mw=float(torch.sqrt(torch.mean(residual**2))),
        eta_c_mean=float(eta_c.mean()),
        q0_mw_mean=float(q0.mean()),
        h_u=float(model.h_u.detach()),
        eta_c_slope=float(model.eta_c_slope.detach()),
        q0_trend=float(model.q0_trend.detach()),
    )


def train(
    model: PINNGrayBox,
    train_data: Tensors,
    val_data: Tensors,
    cfg: Config,
    *,
    t_scale_h: float,
    log_epoch: Callable[[int, dict[str, float], EpochMetrics], None] | None = None,
) -> tuple[dict[str, list[float]], dict[str, torch.Tensor], EpochMetrics]:
    """Fit the PINN and return (history, best_state, best_val_metrics)."""
    tc: TrainConfig = cfg.train
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)

    physics_names = {"eta_c_base", "eta_c_slope", "h_u", "q0_raw", "q0_trend"}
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
    history: dict[str, list[float]] = {k: [] for k in ["epoch", "loss_total", "loss_data", "loss_physics", "loss_bounds", "val_loss_total", "rmse_mw", "rmse_temp_c"]}
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = evaluate(model, val_data, cfg, t_scale_h)
    best_val_loss = best_val.loss_total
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
            loss, parts = _forward_loss(model, batch, cfg, t_scale_h, need_grad=True)
            loss.backward()
            if tc.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            optimizer.step()
            weight = len(idx) / n
            for k in epoch_sums:
                epoch_sums[k] += float(parts[k]) * weight
        scheduler.step()

        if epoch % tc.eval_every == 0 or epoch == tc.epochs:
            val = evaluate(model, val_data, cfg, t_scale_h)
            if val.loss_total < best_val_loss:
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
            history["rmse_temp_c"].append(val.rmse_temp_c)
            if log_epoch is not None:
                log_epoch(epoch, epoch_sums, val)

    model.load_state_dict(best_state)
    return history, best_state, best_val
