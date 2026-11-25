"""Tests for the finite-difference derivative and the sliding windows.

Two properties matter for the v0.5.0 physics term: the derivative of the
measured bath temperature must converge to the true one as the cadence is
refined, and no window may contain samples from another split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import T0, make_frame
from pinn_gray_box.config import DataConfig
from pinn_gray_box.data import (
    FEATURES,
    Standardizer,
    finite_difference_per_hour,
    temporal_split,
)
from pinn_gray_box.train import make_windowed_tensors

# --------------------------------------------------------------------------- #
# dT/dt by finite differences
# --------------------------------------------------------------------------- #
def test_difference_is_exact_for_a_linear_ramp():
    t = np.arange(0.0, 10.0, 0.5)
    values = 1150.0 + 2.0 * t  # 2 K/h
    derivative = finite_difference_per_hour(values, t)

    assert np.allclose(derivative, 2.0, atol=1e-9)


def test_derivative_is_in_kelvin_per_hour():
    """A 30-min step of +0.5 K is 1 K/h, not 0.5 and not 2."""
    derivative = finite_difference_per_hour(np.array([1150.0, 1150.5, 1151.0]), dt_hours=0.5)
    assert derivative[1] == pytest.approx(1.0, rel=1e-9)


def test_derivative_converges_quadratically_on_a_sinusoid():
    """Central differences are O(dt^2): each halving of dt cuts the error ~4x."""
    amplitude, period_h = 5.0, 24.0
    omega = 2.0 * np.pi / period_h
    errors = {}
    for dt in (1.0, 0.5, 0.25):
        t = np.arange(0.0, 72.0, dt)
        values = 1150.0 + amplitude * np.sin(omega * t)
        exact = amplitude * omega * np.cos(omega * t)
        numeric = finite_difference_per_hour(values, t)
        # Compare the interior only: the ends use one-sided stencils.
        errors[dt] = float(np.max(np.abs(numeric[2:-2] - exact[2:-2])))

    assert errors[0.5] < errors[1.0] / 3.0
    assert errors[0.25] < errors[0.5] / 3.0


def test_derivative_handles_non_uniform_cadence():
    t = np.array([0.0, 0.5, 1.2, 1.6, 2.5, 3.0])
    values = 3.0 * t  # constant rate despite the irregular grid
    derivative = finite_difference_per_hour(values, t)
    assert np.allclose(derivative[1:-1], 3.0, atol=1e-9)


def test_short_series_returns_zeros_instead_of_failing():
    assert np.array_equal(finite_difference_per_hour(np.array([1150.0])), np.array([0.0]))


# --------------------------------------------------------------------------- #
# Sliding windows
# --------------------------------------------------------------------------- #
def _frame_and_scaler(n: int = 120, seed: int = 0):
    frame = make_frame(n=n, seed=seed)
    scaler = Standardizer.fit(frame, FEATURES + ["q_ng_mw", "t_bath_c"])
    return frame, scaler


def test_window_count_and_shape():
    frame, scaler = _frame_and_scaler()
    tensors = make_windowed_tensors(frame, scaler, T0, window_length=8, stride=1)

    assert tensors.x.shape == (len(frame) - 8 + 1, 8, len(FEATURES))
    assert len(tensors) == len(frame) - 8 + 1
    # The first scorable row is the end of the first full window.
    assert tensors.row_index[0].item() == 7
    assert tensors.row_index[-1].item() == len(frame) - 1


def test_stride_drops_intermediate_windows():
    frame, scaler = _frame_and_scaler()
    tensors = make_windowed_tensors(frame, scaler, T0, window_length=8, stride=4)

    assert tensors.row_index.tolist() == list(range(7, len(frame), 4))


def test_window_content_matches_the_scaled_rows():
    frame, scaler = _frame_and_scaler()
    tensors = make_windowed_tensors(frame, scaler, T0, window_length=8)
    scaled = scaler.transform(frame, FEATURES)

    # Sample 0 is the window ending at row 7: rows 0..7 of the split.
    assert np.allclose(tensors.x[0].numpy(), scaled[0:8], atol=1e-6)
    # Sample 5 ends at row 12: rows 5..12 -> causal, never the future.
    assert np.allclose(tensors.x[5].numpy(), scaled[5:13], atol=1e-6)


def test_targets_and_timestamps_come_from_the_last_window_sample():
    frame, scaler = _frame_and_scaler()
    tensors = make_windowed_tensors(frame, scaler, T0, window_length=8)
    ends = tensors.row_index.numpy()

    assert np.allclose(tensors.q_mw.numpy(), frame["q_ng_mw"].to_numpy()[ends])
    assert tensors.timestamps.iloc[0] == frame["ts"].iloc[ends[0]]
    assert np.allclose(
        tensors.y_q.numpy(),
        (frame["q_ng_mw"].to_numpy()[ends] - scaler.mean["q_ng_mw"]) / scaler.std["q_ng_mw"],
        atol=1e-5,
    )


def test_windows_never_cross_a_split_boundary():
    """Each split is windowed on its own: no window mixes train with val/test."""
    frame = make_frame(n=300)
    cfg = DataConfig()
    splits = temporal_split(frame, cfg)
    scaler = Standardizer.fit(splits["train"], FEATURES + ["q_ng_mw", "t_bath_c"])

    tensors = {
        name: make_windowed_tensors(part, scaler, T0, window_length=8)
        for name, part in splits.items()
    }
    for name, part in splits.items():
        assert tensors[name].row_index.max().item() < len(part)
        # The first scorable row of val/test is its own 8th sample, so its window
        # starts inside the split and cannot reach the previous block.
        assert tensors[name].row_index.min().item() == 7
        assert len(tensors[name]) == len(part) - 7


def test_temporal_split_keeps_the_embargo_between_blocks():
    frame = make_frame(n=400)
    splits = temporal_split(frame, DataConfig())

    gap = splits["val"]["ts"].iloc[0] - splits["train"]["ts"].iloc[-1]
    assert gap > pd.Timedelta(hours=3)
