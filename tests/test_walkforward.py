"""Tests for the purged walk-forward folds (v0.7.0).

The properties that matter: every block is strictly in the future of its own
training data, the purge is respected, the training window grows with the fold,
and the frames actually sliced are the requested rows.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import make_frame
from pinn_gray_box.walkforward import (
    fold_frames,
    make_folds,
    regime_profile,
    summarize_folds,
)

N_ROWS = 4000


def test_folds_are_chronological_and_non_overlapping():
    folds = make_folds(N_ROWS, n_folds=4, initial_train_frac=0.5, embargo=6)

    assert len(folds) == 4
    previous_test_stop = 0
    for fold in folds:
        t0, t1 = fold.train
        v0, v1 = fold.val
        s0, s1 = fold.test
        assert 0 == t0
        assert t1 <= v0 < v1 <= s0 < s1
        # Test blocks are consecutive and cover the tail of the series.
        assert s0 >= previous_test_stop
        previous_test_stop = s1
    assert folds[-1].test[1] == N_ROWS


def test_purge_separates_consecutive_blocks():
    embargo = 6
    for fold in make_folds(N_ROWS, n_folds=3, embargo=embargo):
        assert fold.val[0] - fold.train[1] == embargo
        assert fold.test[0] - fold.val[1] == embargo


def test_training_window_expands_with_each_fold():
    folds = make_folds(N_ROWS, n_folds=4)
    train_sizes = [fold.train[1] - fold.train[0] for fold in folds]
    assert train_sizes == sorted(train_sizes)
    assert len(set(train_sizes)) == len(train_sizes)  # strictly increasing
    assert train_sizes[0] == int(N_ROWS * 0.5) - 6


def test_test_block_is_the_validation_block_plus_the_purge():
    """The test block keeps its full size; the purge is taken from validation."""
    embargo = 6
    folds = make_folds(N_ROWS, n_folds=4, embargo=embargo)
    for fold in folds:
        val_size = fold.val[1] - fold.val[0]
        test_size = fold.test[1] - fold.test[0]
        assert test_size - val_size == embargo


def test_too_few_rows_are_rejected():
    with pytest.raises(ValueError, match="too few"):
        make_folds(50, n_folds=10, embargo=6)
    with pytest.raises(ValueError, match="n_folds"):
        make_folds(1000, n_folds=0)
    with pytest.raises(ValueError, match="initial_train_frac"):
        make_folds(1000, initial_train_frac=0.95)


def test_frames_match_the_fold_ranges():
    frame = make_frame(n=N_ROWS)
    fold = make_folds(N_ROWS, n_folds=4)[1]
    frames = fold_frames(frame, fold)

    assert len(frames["train"]) == fold.train[1] - fold.train[0]
    assert len(frames["val"]) == fold.val[1] - fold.val[0]
    assert len(frames["test"]) == fold.test[1] - fold.test[0]
    # Each block starts at its own first row and the timestamps are increasing.
    assert frames["test"]["ts"].iloc[0] == frame["ts"].iloc[fold.test[0]]
    assert frames["train"]["ts"].iloc[-1] == frame["ts"].iloc[fold.train[1] - 1]
    for part in frames.values():
        assert part["ts"].is_monotonic_increasing
    # No row is shared between the blocks of a fold.
    starts = {block: bounds[0] for block, bounds in
              (("train", fold.train), ("val", fold.val), ("test", fold.test))}
    assert len(set(starts.values())) == 3


def test_regime_profile_reports_the_operating_state():
    frame = make_frame(n=600)
    folds = make_folds(len(frame), n_folds=2)
    frames = fold_frames(frame, folds[0])
    profile = regime_profile(frames)

    for split in ("train", "val", "test"):
        assert 0.0 <= profile[split]["boost_on_fraction"] <= 1.0
        assert profile[split]["rows"] == len(frames[split])
    # The synthetic frame turns the boosters on (5 MW) periodically.
    assert profile["train"]["boost_on_fraction"] > 0.0


def test_summary_is_mean_and_sample_std_across_folds():
    rows = [
        {"fold": 0.0, "test_rmse_mw": 2.0, "test_bias_mw": -1.0},
        {"fold": 1.0, "test_rmse_mw": 4.0, "test_bias_mw": 1.0},
    ]
    summary = summarize_folds(rows)

    assert summary["n_folds"] == 2.0
    assert summary["test_rmse_mw_mean"] == pytest.approx(3.0)
    assert summary["test_rmse_mw_std"] == pytest.approx(np.sqrt(2.0))
    assert summary["test_bias_mw_mean"] == pytest.approx(0.0)
    # The fold index is not aggregated as a metric.
    assert "fold_mean" not in summary
