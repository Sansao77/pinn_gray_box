"""Unit tests for the gray-box residual (Eq. 1) and the bounds penalty.

These are the tests that matter most: a sign or unit regression in
``balance_residual`` would still produce small losses (the network would just
learn the flipped physics) and would only show up as a quietly worse model.
"""

from __future__ import annotations

import pytest
import torch

from pinn_gray_box.physics import balance_residual, bounds_penalty

CP_MJ_PER_K = 1500.0
ETA_C = 0.5
ETA_EL = 1.0
Q0_MW = 10.0
H_U_MJ_PER_T = 2000.0
PULL_TPH = 27.0
P_B_MW = 4.0


def _residual(*, q_ng_mw, d_temp_dt, eta_c=ETA_C, q0_mw=Q0_MW, h_u=H_U_MJ_PER_T):
    return balance_residual(
        q_ng_mw=torch.tensor([q_ng_mw], dtype=torch.float32),
        p_b_mw=torch.tensor([P_B_MW], dtype=torch.float32),
        pull_tph=torch.tensor([PULL_TPH], dtype=torch.float32),
        d_temp_dt=torch.tensor([d_temp_dt], dtype=torch.float32),
        eta_c=torch.tensor([eta_c], dtype=torch.float32),
        q0_mw=torch.tensor([q0_mw], dtype=torch.float32),
        cp_mj_per_k=CP_MJ_PER_K,
        eta_el=ETA_EL,
        h_u_mj_per_t=torch.tensor([h_u], dtype=torch.float32),
    )


def _steady_state_gas_power() -> float:
    """Gas power that closes the balance at constant bath temperature."""
    return (Q0_MW + H_U_MJ_PER_T * PULL_TPH / 3600.0 - ETA_EL * P_B_MW) / ETA_C


def test_steady_state_balance_is_exactly_zero():
    terms = _residual(q_ng_mw=_steady_state_gas_power(), d_temp_dt=0.0)
    assert terms.residual_mw.item() == pytest.approx(0.0, abs=1e-5)


def test_accumulation_term_converts_kelvin_per_hour_to_mw():
    # 1500 MJ/K * 3.6 K/h = 5400 MJ/h = 1.5 MW
    terms = _residual(q_ng_mw=0.0, d_temp_dt=3.6)
    assert terms.accumulation_mw.item() == pytest.approx(1.5, abs=1e-6)
    assert terms.residual_mw.item() == pytest.approx(1.5 + Q0_MW + H_U_MJ_PER_T * PULL_TPH / 3600.0 - ETA_EL * P_B_MW)


def test_missing_gas_shows_up_in_the_residual():
    """Losing ``delta`` MW of gas must raise the residual by ``eta_c * delta``."""
    delta = 2.0
    base = _residual(q_ng_mw=_steady_state_gas_power(), d_temp_dt=0.0)
    low = _residual(q_ng_mw=_steady_state_gas_power() - delta, d_temp_dt=0.0)
    assert (low.residual_mw - base.residual_mw).item() == pytest.approx(ETA_C * delta, rel=1e-5)


def test_sink_includes_structural_losses_and_glass_enthalpy():
    terms = _residual(q_ng_mw=40.0, d_temp_dt=0.0)
    expected = Q0_MW + H_U_MJ_PER_T * PULL_TPH / 3600.0
    assert terms.sink_mw.item() == pytest.approx(expected, rel=1e-6)


def test_residual_is_differentiable_wrt_gas_power():
    q = torch.tensor([_steady_state_gas_power()], requires_grad=True)
    terms = balance_residual(
        q_ng_mw=q,
        p_b_mw=torch.zeros(1),
        pull_tph=torch.tensor([PULL_TPH]),
        d_temp_dt=torch.zeros(1),
        eta_c=torch.tensor([ETA_C]),
        q0_mw=torch.tensor([Q0_MW]),
        cp_mj_per_k=CP_MJ_PER_K,
        eta_el=ETA_EL,
        h_u_mj_per_t=torch.tensor([H_U_MJ_PER_T]),
    )
    (grad,) = torch.autograd.grad(terms.residual_mw.sum(), q)
    assert grad.item() == pytest.approx(-ETA_C, rel=1e-5)


# --------------------------------------------------------------------------- #
# Bounds penalty (ReLU envelope of the specification)
# --------------------------------------------------------------------------- #
ETA_BOUNDS = (0.30, 0.60)
H_U_BOUNDS = (1500.0, 3000.0)


def test_bounds_penalty_is_zero_inside_the_envelope():
    penalty = bounds_penalty(
        torch.tensor([0.45]), torch.tensor([2000.0]), ETA_BOUNDS, H_U_BOUNDS
    )
    assert penalty.item() == 0.0


def test_bounds_penalty_is_relative_to_each_bound():
    # 0.66 is 10% above the upper bound; 3300 MJ/t is 10% above its upper bound.
    eta_pen = bounds_penalty(torch.tensor([0.66]), torch.tensor([2000.0]), ETA_BOUNDS, H_U_BOUNDS)
    hu_pen = bounds_penalty(torch.tensor([0.45]), torch.tensor([3300.0]), ETA_BOUNDS, H_U_BOUNDS)
    assert eta_pen.item() == pytest.approx(0.1, rel=1e-5)
    assert hu_pen.item() == pytest.approx(0.1, rel=1e-5)
    # Violating both bounds accumulates instead of being averaged away.
    both = bounds_penalty(torch.tensor([0.66]), torch.tensor([3300.0]), ETA_BOUNDS, H_U_BOUNDS)
    assert both.item() == pytest.approx(0.2, rel=1e-5)


def test_lower_violation_is_also_penalised():
    # 0.24 is 20% below the lower bound of 0.30.
    penalty = bounds_penalty(torch.tensor([0.24]), torch.tensor([2000.0]), ETA_BOUNDS, H_U_BOUNDS)
    assert penalty.item() == pytest.approx(0.2, rel=1e-5)


def test_bounds_gradient_pushes_parameters_inwards():
    eta = torch.tensor([0.70], requires_grad=True)
    h_u = torch.tensor([2000.0])
    penalty = bounds_penalty(eta, h_u, ETA_BOUNDS, H_U_BOUNDS)
    (grad,) = torch.autograd.grad(penalty, eta)
    assert grad.item() > 0  # gradient descent lowers eta back into the envelope

    eta_low = torch.tensor([0.20], requires_grad=True)
    penalty_low = bounds_penalty(eta_low, h_u, ETA_BOUNDS, H_U_BOUNDS)
    (grad_low,) = torch.autograd.grad(penalty_low, eta_low)
    assert grad_low.item() < 0  # ... and raises it when it is too low


def test_booster_efficiency_penalty_uses_its_own_bounds():
    inside = bounds_penalty(
        torch.tensor([0.45]),
        torch.tensor([2000.0]),
        ETA_BOUNDS,
        H_U_BOUNDS,
        eta_el=torch.tensor(0.30),
        eta_el_bounds=(0.0, 1.0),
    )
    above = bounds_penalty(
        torch.tensor([0.45]),
        torch.tensor([2000.0]),
        ETA_BOUNDS,
        H_U_BOUNDS,
        eta_el=torch.tensor(1.20),
        eta_el_bounds=(0.0, 1.0),
    )
    below = bounds_penalty(
        torch.tensor([0.45]),
        torch.tensor([2000.0]),
        ETA_BOUNDS,
        H_U_BOUNDS,
        eta_el=torch.tensor(-0.25),
        eta_el_bounds=(0.0, 1.0),
    )
    assert inside.item() == 0.0
    assert above.item() == pytest.approx(0.20, rel=1e-5)
    # The lower edge is 0, so the penalty is normalised by the upper one.
    assert below.item() == pytest.approx(0.25, rel=1e-5)


def test_heat_capacity_penalty_uses_its_own_bounds():
    """v0.7.0 identifies C_p inside [1200, 1800] MJ/K with a relative penalty."""
    kwargs = {"cp_bounds": (1200.0, 1800.0)}
    inside = bounds_penalty(
        torch.tensor([0.45]), torch.tensor([2000.0]), ETA_BOUNDS, H_U_BOUNDS,
        cp=torch.tensor(1500.0), **kwargs,
    )
    above = bounds_penalty(
        torch.tensor([0.45]), torch.tensor([2000.0]), ETA_BOUNDS, H_U_BOUNDS,
        cp=torch.tensor(1890.0), **kwargs,
    )
    below = bounds_penalty(
        torch.tensor([0.45]), torch.tensor([2000.0]), ETA_BOUNDS, H_U_BOUNDS,
        cp=torch.tensor(1140.0), **kwargs,
    )
    assert inside.item() == pytest.approx(0.0, abs=1e-7)
    assert above.item() == pytest.approx(0.05, rel=1e-5)
    assert below.item() == pytest.approx(60.0 / 1800.0, rel=1e-5)
    # Without the argument the penalty is unchanged (v0.6.0 behaviour).
    legacy = bounds_penalty(torch.tensor([0.45]), torch.tensor([2000.0]), ETA_BOUNDS, H_U_BOUNDS)
    assert legacy.item() == 0.0
