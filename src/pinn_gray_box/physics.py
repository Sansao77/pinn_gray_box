"""Differentiable gray-box energy balance (the physics residual).

The residual is the differential form of the article's parametric balance.  The
article writes it at steady state, so that the gas power is a closed-form
function of pull and boosting.  A PINN needs the transient form, which keeps the
thermal accumulation term and lets the network explain where the bath
temperature is *not* in steady state:

    C_p * dT_bath/dt = eta_c(T) * Q_NG + eta_el * P_B - Q_0(t) - h_u * mdot

with every term in MW:

    C_p  [MJ/K]  -> C_p * dT/dt [K/h] / 3600
    eta_c [-], Q_NG [MW]
    eta_el [-], P_B [MW]
    Q_0(t) [MW]        structural losses (walls, crown, openings)
    h_u [MJ/t] * mdot [t/h] / 3600 -> heat carried out by the glass

eta_c(T) and Q_0(t) are the dynamic physics parameters requested by the
specification: eta_c is a linear function of bath temperature around a
reference, and Q_0 is allowed a slow linear drift (refractory wear, regenerator
fouling), which the article identifies as a time trend in Q_0/eta_c.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Theoretical envelope of the pull slope h_u / eta_c reported by the article
# (GJ per tonne of glass).  Lives here so that both the training metrics and the
# evaluation report use the same numbers without a circular import.
PULL_SLOPE_ENVELOPE_GJ_PER_T = (3.6, 6.6)


@dataclass
class PhysicsTerms:
    """Named pieces of the residual, kept for diagnostics and logging."""

    residual_mw: torch.Tensor  # [B], signed imbalance
    accumulation_mw: torch.Tensor
    input_mw: torch.Tensor
    sink_mw: torch.Tensor
    eta_c: torch.Tensor
    q0_mw: torch.Tensor


def balance_residual(
    *,
    q_ng_mw: torch.Tensor,
    p_b_mw: torch.Tensor,
    pull_tph: torch.Tensor,
    d_temp_dt: torch.Tensor,
    eta_c: torch.Tensor,
    q0_mw: torch.Tensor,
    cp_mj_per_k: float,
    eta_el: torch.Tensor | float,
    h_u_mj_per_t: torch.Tensor,
) -> PhysicsTerms:
    """Assemble ``C_p dT/dt - (eta_c Q_NG + eta_el P_B - Q_0 - h_u mdot)``."""
    accumulation = cp_mj_per_k * d_temp_dt / 3600.0  # MJ/h -> MW
    heat_input = eta_c * q_ng_mw + eta_el * p_b_mw
    sink = q0_mw + h_u_mj_per_t * pull_tph / 3600.0
    return PhysicsTerms(
        residual_mw=accumulation - (heat_input - sink),
        accumulation_mw=accumulation,
        input_mw=heat_input,
        sink_mw=sink,
        eta_c=eta_c,
        q0_mw=q0_mw,
    )


def bounds_penalty(
    eta_c: torch.Tensor,
    h_u_mj_per_t: torch.Tensor,
    eta_c_bounds: tuple[float, float],
    h_u_bounds: tuple[float, float],
    eta_el: torch.Tensor | float | None = None,
    eta_el_bounds: tuple[float, float] = (0.0, 1.0),
    cp: torch.Tensor | float | None = None,
    cp_bounds: tuple[float, float] = (1200.0, 1800.0),
) -> torch.Tensor:
    """ReLU plausibility penalty of the specification, in relative units.

    The raw penalties have incompatible units (dimensionless eta_c, MJ/t h_u),
    so each violation is divided by its own bound; that keeps lambda_bounds
    meaningful under a single weight.
    """
    lo, hi = eta_c_bounds
    eta_pen = torch.relu(lo - eta_c) / lo + torch.relu(eta_c - hi) / hi
    lo, hi = h_u_bounds
    hu_pen = torch.relu(lo - h_u_mj_per_t) / lo + torch.relu(h_u_mj_per_t - hi) / hi
    penalty = eta_pen + hu_pen
    if eta_el is not None:
        lo, hi = eta_el_bounds
        eta_el_t = eta_el if torch.is_tensor(eta_el) else torch.tensor(float(eta_el), dtype=penalty.dtype)
        # eta_el can legitimately be bounded at 0, so normalise by the far edge
        # instead of the lower bound (which would divide by zero).
        scale = hi if hi > 0 else 1.0
        penalty = penalty + (torch.relu(lo - eta_el_t) + torch.relu(eta_el_t - hi)) / scale
    if cp is not None:
        # Same relative normalisation for the identified heat capacity (MJ/K).
        lo, hi = cp_bounds
        cp_t = cp if torch.is_tensor(cp) else torch.tensor(float(cp), dtype=penalty.dtype)
        penalty = penalty + (torch.relu(lo - cp_t) + torch.relu(cp_t - hi)) / hi
    return penalty
