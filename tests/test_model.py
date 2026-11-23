"""Tests for the PINN wiring: autograd derivative, physics parameters, determinism."""

from __future__ import annotations

import pytest
import torch

from pinn_gray_box.train import train


def _batch(data):
    _, tensors, t_scale_h = data
    batch = tensors["train"].subset(torch.arange(16))
    return batch, t_scale_h


def test_forward_returns_finite_outputs(model, data):
    batch, t_scale_h = _batch(data)
    out = model(batch.x, batch.phys(t_scale_h), t_hours=batch.x[:, 0])

    for key in ("q_hat_mw", "t_hat_c", "d_temp_dt", "eta_c", "q0_mw", "residual_mw"):
        assert out[key].shape == (16,), key
        assert torch.isfinite(out[key]).all(), key
    assert out["q_hat_mw"].min() > 0.0


def test_bath_temperature_derivative_matches_finite_difference(cfg, data):
    """The autograd branch must be K/h, not K per normalised hour (or scaled twice).

    Run in float64: the finite difference is ~1e-3 K apart on a ~1150 degC
    output, which float32 cannot resolve.
    """
    from conftest import make_model

    scaler, tensors, t_scale_h = data
    torch.manual_seed(0)
    model = make_model(cfg, scaler).double()
    batch = tensors["train"].subset(torch.arange(16))
    phys = {k: v.double() for k, v in batch.phys(t_scale_h).items()}
    eps = 0.05  # in normalised time units

    x = batch.x.double().clone().requires_grad_(True)
    autograd_dt = model(x, phys, t_hours=x[:, 0])["d_temp_dt"].detach()

    with torch.no_grad():
        plus = x.detach().clone()
        minus = x.detach().clone()
        plus[:, 0] += eps
        minus[:, 0] -= eps
        t_plus = model(plus, phys, t_hours=plus[:, 0], need_grad=False)["t_hat_c"]
        t_minus = model(minus, phys, t_hours=minus[:, 0], need_grad=False)["t_hat_c"]
        numeric_dt = (t_plus - t_minus) / (2 * eps) / t_scale_h

    assert torch.allclose(autograd_dt, numeric_dt, rtol=5e-3, atol=1e-5)


def test_derivative_is_zero_when_not_requested(model, data):
    batch, t_scale_h = _batch(data)
    out = model(batch.x, batch.phys(t_scale_h), t_hours=batch.x[:, 0], need_grad=False)
    assert torch.count_nonzero(out["d_temp_dt"]) == 0


def test_eta_c_is_linear_in_bath_temperature(model):
    model.eta_c_base.data.fill_(0.45)
    model.eta_c_slope.data.fill_(-0.05)  # per 100 K
    t_ref = model.cfg.t_ref_c

    eta_ref = model.eta_c(torch.tensor([t_ref])).item()
    eta_hot = model.eta_c(torch.tensor([t_ref + 100.0])).item()
    eta_cold = model.eta_c(torch.tensor([t_ref - 100.0])).item()

    assert eta_ref == pytest.approx(0.45, abs=1e-6)
    assert eta_hot - eta_ref == pytest.approx(-0.05, abs=1e-6)
    assert eta_cold - eta_ref == pytest.approx(0.05, abs=1e-6)


def test_structural_loss_is_positive_and_drifts(model):
    base = model.q0_mw(torch.tensor([0.0])).item()
    later = model.q0_mw(torch.tensor([1.0])).item()

    assert base > 0.0
    assert later - base == model.q0_trend.item()


def test_two_models_with_the_same_seed_are_identical(model_factory, data):
    first = model_factory(7)
    second = model_factory(7)

    batch, t_scale_h = _batch(data)
    out_a = first(batch.x, batch.phys(t_scale_h), t_hours=batch.x[:, 0], need_grad=False)
    out_b = second(batch.x, batch.phys(t_scale_h), t_hours=batch.x[:, 0], need_grad=False)
    assert torch.equal(out_a["q_hat_mw"], out_b["q_hat_mw"])
    assert torch.equal(first.h_u, second.h_u)


def test_training_is_deterministic(cfg, data, model_factory):
    """Same seed -> identical history and identified parameters."""
    _, tensors, t_scale_h = data
    results = []
    for _ in range(2):
        model = model_factory(0)
        history, _, best = train(
            model, tensors["train"], tensors["val"], cfg, t_scale_h=t_scale_h
        )
        results.append((history["rmse_mw"], best.loss_total, float(model.h_u.detach())))

    assert results[0] == results[1]


def test_training_reduces_the_data_loss(cfg, data, model_factory):
    _, tensors, t_scale_h = data
    model = model_factory(0)
    history, _, _ = train(model, tensors["train"], tensors["val"], cfg, t_scale_h=t_scale_h)
    assert history["loss_data"][-1] < history["loss_data"][0]
