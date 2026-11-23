"""Tests for the implied pull slope and the article's physics envelope.

The envelope (3.6–6.6 GJ/t) is the criterion the v1 was built around: it is the
check that separates "the network fits the gas" from "the network recovered the
furnace's heat demand".  A regression in ``identified_parameters`` would silently
turn this diagnostic into a meaningless number.
"""

from __future__ import annotations

import pytest
import torch

from pinn_gray_box.evaluate import PULL_SLOPE_ENVELOPE_GJ_PER_T, identified_parameters


def _set_params(model, *, eta_c: float, h_u: float, slope: float = 0.0, q0: float = 10.0):
    model.eta_c_base.data.fill_(eta_c)
    model.eta_c_slope.data.fill_(slope)
    model.h_u.data.fill_(h_u)
    model.q0_trend.data.fill_(0.0)
    return model


def test_envelope_matches_the_article():
    assert PULL_SLOPE_ENVELOPE_GJ_PER_T == (3.6, 6.6)


def test_implied_slope_is_hu_over_eta(model):
    _set_params(model, eta_c=0.5, h_u=2000.0)
    params = identified_parameters(model, t_median_c=model.cfg.t_ref_c)

    assert params["implied_pull_slope_gj_per_t"] == pytest.approx(2000.0 / 0.5 / 1000.0, rel=1e-6)


def test_literature_parameters_fall_inside_the_envelope(model):
    # The article's nominal pair must be flagged as plausible.
    _set_params(model, eta_c=0.45, h_u=2000.0)
    params = identified_parameters(model, t_median_c=model.cfg.t_ref_c)

    assert params["implied_pull_slope_gj_per_t"] == pytest.approx(4.444, rel=1e-3)
    assert params["implied_slope_in_envelope"] == 1.0


def test_delivered_v1_parameters_are_flagged_outside_by_a_hair(model):
    """The v1 identified h_u/eta_c sits just below the envelope's lower edge.

    This is a documentation test, not a target: if a future version moves the
    slope inside the envelope the flag flips to 1.0 and this test must be updated
    deliberately.
    """
    _set_params(model, eta_c=0.558475, h_u=1988.0017)
    params = identified_parameters(model, t_median_c=model.cfg.t_ref_c)

    assert params["implied_pull_slope_gj_per_t"] == pytest.approx(3.56, abs=5e-3)
    assert params["implied_slope_in_envelope"] == 0.0
    assert params["envelope_lo_gj_per_t"] - params["implied_pull_slope_gj_per_t"] < 0.05


def test_envelope_bounds_are_inclusive(model):
    _set_params(model, eta_c=0.5, h_u=1800.0)  # exactly 3.6 GJ/t
    params = identified_parameters(model, t_median_c=model.cfg.t_ref_c)
    assert params["implied_pull_slope_gj_per_t"] == pytest.approx(3.6, rel=1e-6)
    assert params["implied_slope_in_envelope"] == 1.0

    _set_params(model, eta_c=0.5, h_u=3300.0)  # exactly 6.6 GJ/t
    params = identified_parameters(model, t_median_c=model.cfg.t_ref_c)
    assert params["implied_slope_in_envelope"] == 1.0


def test_eta_c_at_median_bath_follows_the_temperature(model):
    """A temperature slope must shift the reported efficiency and the slope with it."""
    _set_params(model, eta_c=0.50, h_u=2000.0, slope=-0.10)
    cold = identified_parameters(model, t_median_c=model.cfg.t_ref_c - 100.0)
    hot = identified_parameters(model, t_median_c=model.cfg.t_ref_c + 100.0)

    assert cold["eta_c_at_median_bath"] == pytest.approx(0.60, rel=1e-6)
    assert hot["eta_c_at_median_bath"] == pytest.approx(0.40, rel=1e-6)
    # h_u / eta_c: the colder bath requires more heat per tonne.
    assert cold["implied_pull_slope_gj_per_t"] < hot["implied_pull_slope_gj_per_t"]


def test_q0_is_the_softplus_of_the_raw_parameter(model):
    params = identified_parameters(model, t_median_c=model.cfg.t_ref_c)
    expected = float(model.q0_mw(torch.tensor([0.0])).detach())
    assert params["q0_mw"] == pytest.approx(expected, rel=1e-6)
