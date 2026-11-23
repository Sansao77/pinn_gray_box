"""Fixtures shared by the test suite.

The tests never touch the real dataset or the MLflow server: everything is built
from a small synthetic frame with the same columns the pipeline produces.  That
keeps the whole suite in the sub-second range while still exercising the real
``Standardizer``, ``make_tensors`` and ``train`` code paths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pinn_gray_box.config import Config, load_config
from pinn_gray_box.data import FEATURES, Standardizer
from pinn_gray_box.model import PINNGrayBox
from pinn_gray_box.train import Tensors, make_tensors

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
T0 = pd.Timestamp("2023-01-01")


def make_frame(n: int = 240, seed: int = 0) -> pd.DataFrame:
    """Synthetic furnace frame with a plausible (not exact) physics relationship."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(T0, periods=n, freq="30min")
    hours = np.arange(n) * 0.5
    pull = 28.0 + 3.0 * np.sin(hours / 24.0) + rng.normal(0.0, 0.3, n)
    p_b = np.where((np.arange(n) // 12) % 3 == 0, 5.0, 0.0)
    t_bath = 1150.0 + 6.0 * np.sin(hours / 18.0) + rng.normal(0.0, 0.5, n)
    q = 42.0 + 0.35 * pull + 0.1 * (t_bath - 1150.0) - 1.5 * (p_b > 0) + rng.normal(0.0, 0.3, n)
    return pd.DataFrame(
        {
            "ts": ts,
            "t_hours": hours,
            "pull_tph": pull,
            "p_b_mw": p_b,
            "t_crown_c": t_bath + 130.0,
            "t_bath_c": t_bath,
            "q_ng_mw": q,
        }
    )


def build_tensors(n: int = 240, seed: int = 0) -> tuple[Standardizer, dict[str, Tensors], float]:
    frame = make_frame(n=n, seed=seed)
    scaler = Standardizer.fit(frame, FEATURES + ["q_ng_mw", "t_bath_c"])
    split = int(n * 0.7)
    splits = {
        "train": frame.iloc[:split].reset_index(drop=True),
        "val": frame.iloc[split:].reset_index(drop=True),
    }
    tensors = {name: make_tensors(part, scaler, T0) for name, part in splits.items()}
    return scaler, tensors, float(scaler.std["t_hours"])


def make_model(cfg: Config, scaler: Standardizer) -> PINNGrayBox:
    model = PINNGrayBox(cfg.model)
    model.set_scalers(
        scaler.mean["q_ng_mw"],
        scaler.std["q_ng_mw"],
        scaler.mean["t_bath_c"],
        scaler.std["t_bath_c"],
    )
    return model


@pytest.fixture()
def cfg() -> Config:
    """Base config with a short, CPU-friendly training schedule."""
    config = load_config(str(CONFIG_PATH))
    config.train.epochs = 3
    config.train.batch_size = 64
    config.train.eval_every = 1
    config.model.hidden_layers = [16, 16]
    return config


@pytest.fixture()
def data() -> tuple[Standardizer, dict[str, Tensors], float]:
    return build_tensors()


@pytest.fixture()
def model_factory(cfg: Config, data):
    """Build a seeded model on the synthetic data: ``model_factory(seed)``."""
    scaler, _, _ = data

    def factory(seed: int = 0) -> PINNGrayBox:
        torch.manual_seed(seed)
        return make_model(cfg, scaler)

    return factory


@pytest.fixture()
def model(model_factory) -> PINNGrayBox:
    return model_factory(0)
