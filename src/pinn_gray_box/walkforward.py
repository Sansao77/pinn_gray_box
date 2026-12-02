"""Purged walk-forward validation (v0.7.0).

The single chronological split of v0.1-v0.6 puts the test period in a regime the
training period does not contain (boosting on 25 % of the training rows versus
95 % of the test rows), which is the root cause of the documented level bias.
This module builds *expanding-origin* folds instead: every test block is preceded
by its own validation block and by all data before it, so each block is scored by
a model that had the chance to see a similar regime.

Layout for ``n_folds=4`` and ``initial_train_frac=0.5``::

    |---- initial train ----| val | test | val | test | val | test | val | test |
    |<------- fold 0 train ------->|
    |<------------- fold 1 train -------------->|
    ...

A purge (``embargo`` samples, 3 h by default) is removed between train/val and
val/test so that the autocorrelation of adjacent 30-min samples cannot leak across
the boundary.  Window warm-up stays inside each block, as in the fixed split.

Everything here is pure index arithmetic: the training loop lives in
``cli.cmd_walkforward``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """Half-open row ranges ``[start, stop)`` of one walk-forward fold."""

    index: int
    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]

    def as_dict(self) -> dict[str, object]:
        return {
            "fold": self.index,
            "train_rows": self.train[1] - self.train[0],
            "val_rows": self.val[1] - self.val[0],
            "test_rows": self.test[1] - self.test[0],
            "train_start": self.train[0],
            "train_stop": self.train[1],
            "val_start": self.val[0],
            "val_stop": self.val[1],
            "test_start": self.test[0],
            "test_stop": self.test[1],
        }


def make_folds(
    n_rows: int,
    n_folds: int = 4,
    initial_train_frac: float = 0.5,
    embargo: int = 6,
) -> list[Fold]:
    """Expanding-origin folds with a purge between consecutive blocks.

    The first ``initial_train_frac`` of the series is the minimum training
    window; the rest is cut into ``n_folds`` equal test blocks, each preceded by a
    validation block of the same size.  Fold ``k`` trains on everything before its
    validation block, so the training set grows with ``k`` while every test block
    is strictly in the future of its own training data.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    if not 0.0 < initial_train_frac < 0.9:
        raise ValueError("initial_train_frac must be in (0, 0.9)")
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")

    n_initial = int(n_rows * initial_train_frac)
    remaining = n_rows - n_initial
    block = remaining // (2 * n_folds)
    if block <= embargo:
        raise ValueError(
            f"{n_rows} rows are too few for {n_folds} folds with embargo {embargo}"
        )

    folds: list[Fold] = []
    for k in range(n_folds):
        val_start = n_initial + 2 * block * k
        test_start = val_start + block
        train_stop = max(0, val_start - embargo)
        val_stop = test_start - embargo
        test_stop = min(n_rows, test_start + block)
        if train_stop <= 0 or val_stop <= val_start or test_stop <= test_start:
            raise ValueError(f"fold {k} would be empty; reduce n_folds or the embargo")
        folds.append(
            Fold(
                index=k,
                train=(0, train_stop),
                val=(val_start, val_stop),
                test=(test_start, test_stop),
            )
        )
    return folds


def fold_frames(frame: pd.DataFrame, fold: Fold) -> dict[str, pd.DataFrame]:
    """Slice the cleaned frame into the three blocks of ``fold`` (copies)."""

    def cut(bounds: tuple[int, int]) -> pd.DataFrame:
        start, stop = bounds
        return frame.iloc[start:stop].reset_index(drop=True).copy()

    return {"train": cut(fold.train), "val": cut(fold.val), "test": cut(fold.test)}


def regime_profile(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, float]]:
    """Small operating-regime summary of each block, for the fold report.

    It is the evidence that walk-forward changes the regime mix: the fixed split
    has a training block with the boosters mostly off and a test block with them
    mostly on, while the folds fill that gap progressively.
    """
    profile: dict[str, dict[str, float]] = {}
    for name, part in frames.items():
        if part.empty:
            continue
        profile[name] = {
            "rows": float(len(part)),
            "boost_on_fraction": float((part["p_b_mw"] > 0.5).mean()),
            "mean_pull_tph": float(part["pull_tph"].mean()),
            "mean_t_bath_c": float(part["t_bath_c"].mean()),
            "mean_q_ng_mw": float(part["q_ng_mw"].mean()),
        }
    return profile


def summarize_folds(rows: list[dict[str, float]]) -> dict[str, float]:
    """Mean and standard deviation of every numeric metric across folds."""
    numeric = {
        key: np.asarray(
            [row[key] for row in rows if isinstance(row.get(key), (int, float))],
            dtype=np.float64,
        )
        for key in {k for row in rows for k in row}
    }
    summary: dict[str, float] = {"n_folds": float(len(rows))}
    for key, values in numeric.items():
        if values.size == 0:
            continue
        if key == "fold":
            continue
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
    return summary
