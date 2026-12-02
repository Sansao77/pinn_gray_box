"""Tests for the v0.5.0 PINN wiring.

Covers the windowed input contract, the decoupling of the physics residual from
any reconstructed temperature, the temporal backbones and determinism.
"""

from __future__ import annotations

import pytest
import torch

from pinn_gray_box.data import FEATURES, REGIME_FEATURES
from pinn_gray_box.model import PINNGrayBox, build_backbone
from pinn_gray_box.train import selection_score, train


def _batch(data, n: int = 16):
    _, tensors = data
    return tensors["train"].subset(torch.arange(n))


def test_forward_returns_finite_outputs(model, data):
    batch = _batch(data)
    out = model(batch.x, batch.phys())

    for key in ("q_hat_mw", "d_temp_dt", "eta_c", "q0_mw", "residual_mw"):
        assert out[key].shape == (16,), key
        assert torch.isfinite(out[key]).all(), key
    assert out["q_hat_mw"].min() > 0.0


def test_input_is_a_window_tensor(cfg, data):
    """The backbone consumes (batch, window_length, features), not a flat row."""
    _, tensors = data
    batch = tensors["train"].subset(torch.arange(4))

    assert batch.x.dim() == 3
    expected = len(FEATURES) + (len(REGIME_FEATURES) if cfg.data.regime_features else 0)
    assert batch.x.shape[1:] == (cfg.data.window_length, expected)
    assert len(batch) == 4


def test_physics_uses_the_measured_derivative(model, data):
    """``d_temp_dt`` must come from the measured series, untouched by the network.

    This is the structural change of v0.5.0: the energy balance no longer sees a
    reconstructed bath temperature, so the residual cannot absorb a network
    reconstruction error.
    """
    batch = _batch(data)
    out = model(batch.x, batch.phys())

    assert out["d_temp_dt"] is batch.phys()["d_temp_dt"] or torch.equal(
        out["d_temp_dt"], batch.d_temp_dt
    )
    # And it must be a real (finite-difference) derivative of the measurement,
    # not a zero placeholder or a scaled copy of the network output.
    assert torch.count_nonzero(batch.d_temp_dt) > 0
    assert batch.d_temp_dt.abs().max() < 50.0  # K/h, physically plausible
    # And the residual must react to it: a faster-heating bath shifts the balance.
    faster = dict(batch.phys())
    faster["d_temp_dt"] = faster["d_temp_dt"] + 5.0
    with_slow = model(batch.x, batch.phys())["residual_mw"].detach()
    with_fast = model(batch.x, faster)["residual_mw"].detach()
    assert (with_fast - with_slow).abs().min() > 0.0


def test_there_is_no_reconstructed_temperature_output(model, data):
    batch = _batch(data)
    out = model(batch.x, batch.phys())

    assert "t_hat_c" not in out
    assert not hasattr(model, "head_t")


def test_prediction_uses_the_window_history(model, data):
    """The output must depend on previous samples, not only on the last row.

    A pointwise MLP would ignore every index but the last one.  The receptive
    field of the test TCN (two blocks, kernel 3, dilations 1 and 2) is 7 samples,
    so index 0 is padding and the remaining history must matter.
    """
    batch = _batch(data, n=4)
    baseline = model(batch.x, batch.phys())["q_hat_mw"].detach().clone()

    sensitive = 0
    for i in range(1, batch.x.shape[1]):
        perturbed = batch.x.clone()
        perturbed[:, i, :] += 0.1
        changed = model(perturbed, batch.phys())["q_hat_mw"].detach()
        sensitive += int((changed - baseline).abs().max() > 1e-6)
    assert sensitive >= batch.x.shape[1] - 2


def test_both_backbones_are_available(cfg, data):
    _, tensors = data
    batch = tensors["train"].subset(torch.arange(8))

    for kind in ("tcn", "gru"):
        cfg.model.backbone = kind
        torch.manual_seed(0)
        model = PINNGrayBox(cfg.model, input_dim=batch.x.shape[-1])
        model.set_scalers(0.0, 1.0)
        out = model(batch.x, batch.phys())
        assert torch.isfinite(out["q_hat_mw"]).all(), kind
        assert out["q_hat_mw"].shape == (8,), kind


def test_unknown_backbone_is_rejected(cfg):
    cfg.model.backbone = "transformer"
    with pytest.raises(ValueError, match="Unknown backbone"):
        build_backbone(cfg.model, 5)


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

    batch = _batch(data)
    out_a = first(batch.x, batch.phys())
    out_b = second(batch.x, batch.phys())
    assert torch.equal(out_a["q_hat_mw"], out_b["q_hat_mw"])
    assert torch.equal(first.h_u, second.h_u)


def test_training_is_deterministic(cfg, data, model_factory):
    """Same seed -> identical history and identified parameters."""
    _, tensors = data
    results = []
    for _ in range(2):
        model = model_factory(0)
        history, _, best = train(model, tensors["train"], tensors["val"], cfg)
        results.append(
            (
                history["rmse_mw"],
                best.loss_total,
                float(model.h_u.detach()),
                float(best.implied_pull_slope_gj_per_t),
            )
        )

    assert results[0] == results[1]


def test_training_reduces_the_data_loss(cfg, data, model_factory):
    _, tensors = data
    model = model_factory(0)
    history, _, _ = train(model, tensors["train"], tensors["val"], cfg)
    assert history["loss_data"][-1] < history["loss_data"][0]


def test_booster_efficiency_is_identified_instead_of_fixed(model, data):
    """eta_el is a learned parameter, so the balance can reject the article 1.0."""
    batch = _batch(data)
    out = model(batch.x, batch.phys())
    assert model.eta_el.requires_grad
    assert model.eta_el.grad is None
    out["residual_mw"].sum().backward()
    assert model.eta_el.grad is not None
    assert float(model.eta_el.grad).__abs__() > 0.0


def test_bounds_include_the_booster_efficiency(model):
    inside = model.bounds(torch.tensor([0.45]), (0.30, 0.60), (1500.0, 3000.0), (0.0, 1.0))
    assert inside.item() == pytest.approx(0.0, abs=1e-7)
    model.eta_el.data.fill_(1.25)
    outside = model.bounds(torch.tensor([0.45]), (0.30, 0.60), (1500.0, 3000.0), (0.0, 1.0))
    assert outside.item() == pytest.approx(0.25, rel=1e-5)


def test_cp_is_identified_only_when_enabled(cfg, data):
    """v0.7.0: C_p is a bounded parameter when identify_cp is on, a constant otherwise."""
    _, tensors = data
    batch = tensors["train"].subset(torch.arange(8))
    dim = batch.x.shape[-1]

    cfg.model.identify_cp = True
    torch.manual_seed(0)
    identified = PINNGrayBox(cfg.model, input_dim=dim)
    assert "cp" in dict(identified.named_parameters())
    assert float(identified.cp_value().detach()) == pytest.approx(cfg.model.cp_mj_per_k)
    identified(batch.x, batch.phys())["residual_mw"].sum().backward()
    assert identified.cp.grad is not None

    cfg.model.identify_cp = False
    torch.manual_seed(0)
    fixed = PINNGrayBox(cfg.model, input_dim=dim)
    assert "cp" not in dict(fixed.named_parameters())
    assert float(fixed.cp_value()) == pytest.approx(cfg.model.cp_mj_per_k)


def test_cp_moves_the_energy_balance(cfg, data):
    """Doubling the identified heat capacity must change the residual."""
    _, tensors = data
    batch = tensors["train"].subset(torch.arange(8))
    cfg.model.identify_cp = True
    torch.manual_seed(0)
    model = PINNGrayBox(cfg.model, input_dim=batch.x.shape[-1])
    before = model(batch.x, batch.phys())["residual_mw"].detach().clone()
    with torch.no_grad():
        model.cp.mul_(1.2)
    after = model(batch.x, batch.phys())["residual_mw"].detach()
    assert (after - before).abs().max() > 1e-3


def test_cp_bounds_are_penalised(cfg, data):
    _, tensors = data
    batch = tensors["train"].subset(torch.arange(4))
    cfg.model.identify_cp = True
    torch.manual_seed(0)
    model = PINNGrayBox(cfg.model, input_dim=batch.x.shape[-1])
    inside = model.bounds(torch.tensor([0.45]), (0.30, 0.60), (1500.0, 3000.0), (0.0, 1.0))
    assert float(inside.detach()) == pytest.approx(0.0, abs=1e-7)
    with torch.no_grad():
        model.cp.fill_(1900.0)
    outside = model.bounds(torch.tensor([0.45]), (0.30, 0.60), (1500.0, 3000.0), (0.0, 1.0))
    assert float(outside.detach()) == pytest.approx((1900.0 - 1800.0) / 1800.0, rel=1e-5)


def test_selection_score_penalises_outside_the_envelope():
    inside = selection_score(2.0, 4.5, penalty_mw=0.5)
    outside = selection_score(2.0, 7.5, penalty_mw=0.5)
    assert inside == pytest.approx(2.0)
    assert outside == pytest.approx(2.5)
    # A clearly worse in-envelope model still loses to a much better one outside.
    assert selection_score(2.0, 4.5, penalty_mw=0.5) > selection_score(1.0, 7.5, penalty_mw=0.5)


def test_multiobjective_selection_picks_the_best_score(cfg, data, model_factory):
    """The returned checkpoint must have the lowest score seen during training."""
    _, tensors = data
    cfg.train.selection = "multiobjective"
    cfg.train.epochs = 4
    model = model_factory(0)
    history, _, best = train(model, tensors["train"], tensors["val"], cfg)

    assert "selection_score" in history
    assert len(history["selection_score"]) == len(history["epoch"])
    assert best.selection_score <= min(history["selection_score"]) + 1e-9
