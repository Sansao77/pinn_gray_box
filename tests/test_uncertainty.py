"""Tests for the seed-ensemble arithmetic (v0.7.0)."""

from __future__ import annotations

import numpy as np
import pytest

from pinn_gray_box.uncertainty import (
    crps_ensemble,
    ensemble_report,
    ensemble_stats,
    interval_coverage,
    mean_interval_width,
    parameter_summary,
)


def test_stats_of_identical_members_have_no_spread():
    preds = np.tile(np.array([10.0, 20.0, 30.0]), (3, 1))
    stats = ensemble_stats(preds)

    assert np.allclose(stats["mean"], [10.0, 20.0, 30.0])
    assert np.allclose(stats["std"], 0.0)
    # With zero spread the 90 % interval collapses on the prediction.
    assert np.allclose(stats["lo90"], stats["hi90"])


def test_stats_use_the_member_spread():
    preds = np.array([[9.0, 19.0], [11.0, 21.0], [10.0, 20.0]])
    stats = ensemble_stats(preds)

    assert np.allclose(stats["mean"], [10.0, 20.0])
    assert stats["std"][0] == pytest.approx(1.0)
    assert np.all(stats["lo90"] <= stats["mean"])
    assert np.all(stats["mean"] <= stats["hi90"])


def test_stats_reject_degenerate_inputs():
    with pytest.raises(ValueError, match="expected"):
        ensemble_stats(np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match="two members"):
        ensemble_stats(np.zeros((1, 5)))


def test_coverage_and_width():
    y = np.array([1.0, 2.0, 100.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([2.0, 1.0, 50.0])

    assert interval_coverage(y, lo, hi) == pytest.approx(1.0 / 3.0)
    assert mean_interval_width(lo, hi) == pytest.approx((2.0 + 1.0 + 50.0) / 3.0)


def test_crps_is_zero_for_a_perfect_deterministic_ensemble():
    y = np.array([1.0, 2.0, 3.0])
    preds = np.tile(y, (4, 1))
    assert np.allclose(crps_ensemble(y, preds), 0.0)


def test_crps_grows_with_bias():
    y = np.array([10.0, 10.0])
    centred = np.array([[9.5, 9.5], [10.5, 10.5]])
    biased = np.array([[11.5, 11.5], [12.5, 12.5]])
    # A centred ensemble beats an equally wide but biased one.
    assert crps_ensemble(y, centred).mean() < crps_ensemble(y, biased).mean()


def test_crps_of_a_symmetric_two_member_ensemble_is_half_the_half_width():
    """CRPS reduces to E|x - y| - 0.5 E|x - x'|."""
    delta = 2.0
    y = np.array([10.0])
    symmetric = np.array([[10.0 - delta], [10.0 + delta]])
    assert crps_ensemble(y, symmetric)[0] == pytest.approx(delta / 2.0)
    # A spread twice as wide about the same centre costs twice as much.
    wider = np.array([[10.0 - 2 * delta], [10.0 + 2 * delta]])
    assert crps_ensemble(y, wider)[0] == pytest.approx(delta)


def test_report_contains_the_expected_quantities():
    rng = np.random.default_rng(0)
    y = rng.normal(50.0, 3.0, size=200)
    preds = np.vstack([y + rng.normal(0.0, 1.0, size=200) for _ in range(5)])
    report = ensemble_report(y, preds)

    for key in (
        "rmse_ensemble_mw",
        "mae_ensemble_mw",
        "bias_ensemble_mw",
        "rmse_member_mean_mw",
        "mean_predictive_std_mw",
        "coverage_90",
        "mean_interval_width_mw",
        "crps_mw",
        "corr_abs_error_vs_std",
    ):
        assert key in report, key
    assert report["n_members"] == 5.0
    assert 0.5 < report["coverage_90"] <= 1.0
    assert report["rmse_ensemble_mw"] < report["rmse_member_mean_mw"]


def test_parameter_summary_reports_mean_and_spread():
    summary = parameter_summary({"eta_el": [0.90, 0.95, 1.00], "cp": [1400.0, 1500.0, 1600.0]})

    assert summary["eta_el"]["mean"] == pytest.approx(0.95)
    assert summary["eta_el"]["min"] == pytest.approx(0.90)
    assert summary["eta_el"]["max"] == pytest.approx(1.00)
    assert summary["cp"]["std"] == pytest.approx(100.0)
