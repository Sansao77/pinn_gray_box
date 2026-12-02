"""PINN architecture (v0.7.0): a temporal backbone plus gray-box physics heads.

The model reads a sliding window of measurements

    (batch, window_length, [t, mdot, P_B, T_crown, T_bath])

and estimates the natural-gas power ``Q_NG`` of the window's **last** sample.
The backbone is either a causal TCN (dilated convolutions) or a causal GRU, so
the prediction of a sample may depend on its past but never on its future.

Two changes with respect to v0.1.0:

* there is no reconstructed bath-temperature output any more.  ``dT_bath/dt`` in
  the energy balance is the finite difference of the *measured* thermocouple
  series (see ``data.finite_difference_per_hour``), which decouples the
  reconstruction error from the thermodynamic residual;
* the pointwise MLP was replaced by the temporal backbones above, so the
  thermal hysteresis of the glass bath is represented by the window instead of
  only by the instantaneous ``C_p dT/dt`` term.

The gray-box parameters ``eta_c(T)``, ``Q_0(t)``, ``h_u``, ``eta_el`` and --
optionally, in v0.7.0 -- the bath heat capacity ``C_p`` are learned jointly with
the network and stay unconstrained: the bounds are enforced by the soft ReLU
penalty, so the identified values can be inspected instead of being clipped
silently.  ``C_p`` is only identified when ``model.identify_cp`` is enabled;
otherwise the literature prior is used as a constant, which is what keeps
v0.6.0 checkpoints loadable.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .config import ModelConfig
from .physics import PhysicsTerms, balance_residual, bounds_penalty

ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}


class MLP(nn.Module):
    """Small feed-forward head (also the v0.1.0 backbone, kept for the head)."""

    def __init__(self, in_dim: int, hidden: list[int], activation: str, dropout: float = 0.0):
        super().__init__()
        act = ACTIVATIONS[activation]
        layers: list[nn.Module] = []
        last = in_dim
        for width in hidden:
            layers += [nn.Linear(last, width), act()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = width
        self.body = nn.Sequential(*layers)
        self.out_dim = last
        self._init()

    def _init(self) -> None:
        for module in self.body:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class CausalConvBlock(nn.Module):
    """Dilated convolution that only looks at the past (left padding)."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = nn.ConstantPad1d(((kernel_size - 1) * dilation, 0), 0.0)
        self.conv = nn.Conv1d(c_in, c_out, kernel_size, dilation=dilation)
        self.act = nn.Tanh()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        self.residual = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(self.pad(x))
        return self.dropout(self.act(out + self.residual(x)))


class TCN(nn.Module):
    """Causal Temporal Convolutional Network over ``(batch, window, features)``."""

    def __init__(self, in_dim: int, channels: list[int], kernel_size: int, dropout: float):
        super().__init__()
        blocks: list[nn.Module] = []
        last = in_dim
        for i, width in enumerate(channels):
            blocks.append(CausalConvBlock(last, width, kernel_size, dilation=2**i, dropout=dropout))
            last = width
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, W, F) -> (B, F, W), convolve, keep the last (current) timestep.
        hidden = self.blocks(x.transpose(1, 2))
        return hidden[:, :, -1]


class GRUNet(nn.Module):
    """Causal GRU over ``(batch, window, features)``; returns the last state."""

    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(
            in_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.out_dim = hidden
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, state = self.gru(x)
        return self.dropout(state[-1])


def build_backbone(cfg: ModelConfig, in_dim: int) -> nn.Module:
    kind = cfg.backbone.lower()
    if kind == "tcn":
        return TCN(in_dim, list(cfg.tcn_channels), cfg.tcn_kernel_size, cfg.dropout)
    if kind == "gru":
        return GRUNet(in_dim, cfg.gru_hidden, cfg.gru_layers, cfg.dropout)
    raise ValueError(f"Unknown backbone '{cfg.backbone}': expected 'tcn' or 'gru'")


class PINNGrayBox(nn.Module):
    """Physics-informed gray-box model of the float glass furnace."""

    def __init__(self, model_cfg: ModelConfig, input_dim: int = 5):
        super().__init__()
        self.cfg = model_cfg
        self.input_dim = int(input_dim)
        self.backbone = build_backbone(model_cfg, self.input_dim)
        self.head = MLP(
            self.backbone.out_dim, model_cfg.hidden_layers, model_cfg.activation, model_cfg.dropout
        )
        self.head_q = nn.Linear(self.head.out_dim, 1)

        # Learnable gray-box parameters, initialised at literature-plausible
        # values.  They stay unconstrained on purpose: the bounds are enforced by
        # the soft ReLU penalty, so the identified value itself can be inspected
        # instead of being clipped silently.
        self.eta_c_base = nn.Parameter(torch.tensor(float(model_cfg.eta_c_init)))
        self.eta_c_slope = nn.Parameter(torch.zeros(1))  # per 100 K of bath temperature
        self.h_u = nn.Parameter(torch.tensor(float(model_cfg.h_u_init)))
        self.q0_raw = nn.Parameter(torch.tensor(_inv_softplus(model_cfg.q0_init)))
        self.q0_trend = nn.Parameter(torch.zeros(1))  # MW per year
        # Booster efficiency, identified instead of fixed at 1.0: the data can
        # reject the assumption that electrical heat fully enters the bath.
        self.eta_el = nn.Parameter(torch.tensor(float(model_cfg.eta_el)))
        # Bath heat capacity (MJ/K).  v0.7.0 can identify it around the prior;
        # the strong bounds are what keep it from trading off against Q_0.
        self.identify_cp = bool(model_cfg.identify_cp)
        if self.identify_cp:
            self.cp = nn.Parameter(torch.tensor(float(model_cfg.cp_mj_per_k)))

        # Normalisation of the target, filled by ``set_scalers``.
        self.register_buffer("q_mean", torch.zeros(1))
        self.register_buffer("q_std", torch.ones(1))

    # ------------------------------------------------------------------ #
    def set_scalers(self, q_mean: float, q_std: float) -> None:
        self.q_mean.fill_(q_mean)
        self.q_std.fill_(q_std)

    def eta_c(self, t_bath_c: torch.Tensor) -> torch.Tensor:
        """Combustion efficiency as a linear function of bath temperature."""
        return self.eta_c_base + self.eta_c_slope * (t_bath_c - self.cfg.t_ref_c) / 100.0

    def q0_mw(self, t_years: torch.Tensor) -> torch.Tensor:
        """Structural losses (MW) with a slow linear drift in time."""
        return torch.nn.functional.softplus(self.q0_raw) + self.q0_trend * t_years

    def cp_value(self) -> torch.Tensor:
        """Identified heat capacity, or the fixed prior when not identified."""
        if self.identify_cp:
            return self.cp
        return torch.as_tensor(
            float(self.cfg.cp_mj_per_k), dtype=self.eta_c_base.dtype, device=self.eta_c_base.device
        )

    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor, phys: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run the backbone and assemble the residual.

        ``x`` is the normalised window ``(B, window_length, 5)``; ``phys`` holds
        the last-step inputs in physical units, including ``d_temp_dt`` -- the
        finite difference of the *measured* bath temperature, in K/h.
        """
        hidden = self.head(self.backbone(x))
        q_hat_norm = self.head_q(hidden).squeeze(-1)
        q_hat_mw = q_hat_norm * self.q_std + self.q_mean

        eta_c = self.eta_c(phys["t_bath_c"])
        q0 = self.q0_mw(phys["t_years"])
        terms: PhysicsTerms = balance_residual(
            q_ng_mw=q_hat_mw,
            p_b_mw=phys["p_b_mw"],
            pull_tph=phys["pull_tph"],
            d_temp_dt=phys["d_temp_dt"],
            eta_c=eta_c,
            q0_mw=q0,
            cp_mj_per_k=self.cp_value(),
            eta_el=self.eta_el,
            h_u_mj_per_t=self.h_u,
        )
        return {
            "q_hat_norm": q_hat_norm,
            "q_hat_mw": q_hat_mw,
            "d_temp_dt": phys["d_temp_dt"],
            "eta_c": eta_c,
            "q0_mw": q0,
            "residual_mw": terms.residual_mw,
        }

    def bounds(
        self,
        eta_c: torch.Tensor,
        eta_c_bounds,
        h_u_bounds,
        eta_el_bounds=(0.0, 1.0),
        cp_bounds=(1200.0, 1800.0),
    ) -> torch.Tensor:
        return bounds_penalty(
            eta_c,
            self.h_u,
            eta_c_bounds,
            h_u_bounds,
            eta_el=self.eta_el,
            eta_el_bounds=eta_el_bounds,
            cp=self.cp_value() if self.identify_cp else None,
            cp_bounds=cp_bounds,
        )

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _inv_softplus(value: float) -> float:
    """Inverse of softplus, used to initialise a positive parameter."""
    return math.log(math.expm1(max(value, 1e-6)))
