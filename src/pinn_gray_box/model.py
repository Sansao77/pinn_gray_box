"""PINN architecture: a small MLP plus parametric gray-box physics heads.

The network maps the five measured inputs

    [t, mdot, P_B, T_crown, T_bath]

to the estimated natural-gas power ``Q_NG`` and to a reconstructed bath
temperature ``T_bath``.  The second output is what makes the accumulation term
``C_p dT/dt`` differentiable with respect to time.  Two physics parameters are
learned alongside the network: a temperature-dependent combustion efficiency
``eta_c(T)`` and a drifting structural loss ``Q_0(t)``.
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


class PINNGrayBox(nn.Module):
    """Physics-informed gray-box model of the float glass furnace."""

    def __init__(self, model_cfg: ModelConfig):
        super().__init__()
        self.cfg = model_cfg
        self.backbone = MLP(5, model_cfg.hidden_layers, model_cfg.activation, model_cfg.dropout)
        self.head_q = nn.Linear(self.backbone.out_dim, 1)
        self.head_t = nn.Linear(self.backbone.out_dim, 1)

        # Learnable gray-box parameters, initialised at literature-plausible
        # values.  They stay unconstrained on purpose: the bounds are enforced by
        # the soft ReLU penalty, so the identified value itself can be inspected
        # instead of being clipped silently.
        self.eta_c_base = nn.Parameter(torch.tensor(float(model_cfg.eta_c_init)))
        self.eta_c_slope = nn.Parameter(torch.zeros(1))  # per 100 K of bath temperature
        self.h_u = nn.Parameter(torch.tensor(float(model_cfg.h_u_init)))
        self.q0_raw = nn.Parameter(torch.tensor(_inv_softplus(model_cfg.q0_init)))
        self.q0_trend = nn.Parameter(torch.zeros(1))  # MW per year

        # Normalisation of the targets, filled by ``set_scalers``.
        self.register_buffer("q_mean", torch.zeros(1))
        self.register_buffer("q_std", torch.ones(1))
        self.register_buffer("t_mean", torch.zeros(1))
        self.register_buffer("t_std", torch.ones(1))

    # ------------------------------------------------------------------ #
    def set_scalers(self, q_mean: float, q_std: float, t_mean: float, t_std: float) -> None:
        self.q_mean.fill_(q_mean)
        self.q_std.fill_(q_std)
        self.t_mean.fill_(t_mean)
        self.t_std.fill_(t_std)

    def eta_c(self, t_bath_c: torch.Tensor) -> torch.Tensor:
        """Combustion efficiency as a linear function of bath temperature."""
        return self.eta_c_base + self.eta_c_slope * (t_bath_c - self.cfg.t_ref_c) / 100.0

    def q0_mw(self, t_years: torch.Tensor) -> torch.Tensor:
        """Structural losses (MW) with a slow linear drift in time."""
        return torch.nn.functional.softplus(self.q0_raw) + self.q0_trend * t_years

    # ------------------------------------------------------------------ #
    def forward(
        self,
        x: torch.Tensor,
        phys: dict[str, torch.Tensor],
        *,
        t_hours: torch.Tensor,
        need_grad: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run the network and assemble the residual.

        ``x`` holds the normalised features; ``phys`` holds every input already
        converted back to physical units (MW, t/h, degC, hours).
        """
        if need_grad and not x.requires_grad:
            x = x.detach().requires_grad_(True)
        hidden = self.backbone(x)
        q_hat_norm = self.head_q(hidden).squeeze(-1)
        t_hat_norm = self.head_t(hidden).squeeze(-1)

        q_hat_mw = q_hat_norm * self.q_std + self.q_mean
        t_hat_c = t_hat_norm * self.t_std + self.t_mean

        dtemp_dt = torch.zeros_like(t_hat_c)
        if need_grad:
            (grad,) = torch.autograd.grad(
                t_hat_c.sum(),
                x,
                create_graph=True,
                retain_graph=True,
            )
            # ``t_hat_c`` is already in degC, so the gradient is K per
            # normalised-time unit: dividing by the time scale gives K/h.  Do not
            # multiply by ``t_std`` here -- that factor is already inside the
            # gradient and applying it twice inflated C_p dT/dt by ~one order of
            # magnitude (caught by tests/test_model.py).
            dtemp_dt = grad[:, 0] / phys["t_scale_h"]

        eta_c = self.eta_c(phys["t_bath_c"])
        q0 = self.q0_mw(phys["t_years"])
        terms: PhysicsTerms = balance_residual(
            q_ng_mw=q_hat_mw,
            p_b_mw=phys["p_b_mw"],
            pull_tph=phys["pull_tph"],
            d_temp_dt=dtemp_dt,
            eta_c=eta_c,
            q0_mw=q0,
            cp_mj_per_k=self.cfg.cp_mj_per_k,
            eta_el=self.cfg.eta_el,
            h_u_mj_per_t=self.h_u,
        )
        return {
            "q_hat_norm": q_hat_norm,
            "t_hat_norm": t_hat_norm,
            "q_hat_mw": q_hat_mw,
            "t_hat_c": t_hat_c,
            "d_temp_dt": dtemp_dt,
            "eta_c": eta_c,
            "q0_mw": q0,
            "residual_mw": terms.residual_mw,
        }

    def bounds(self, eta_c: torch.Tensor, eta_c_bounds, h_u_bounds) -> torch.Tensor:
        return bounds_penalty(eta_c, self.h_u, eta_c_bounds, h_u_bounds)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _inv_softplus(value: float) -> float:
    """Inverse of softplus, used to initialise a positive parameter."""
    return math.log(math.expm1(max(value, 1e-6)))
