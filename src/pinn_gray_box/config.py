"""Configuration objects for the PINN gray-box pipeline.

Everything that controls a run (data window, split, network topology, loss
weights, optimiser, MLflow target) is defined here and can be overridden from a
YAML file, so a run is fully reproducible from its MLflow parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    raw_path: str = "data/brutos/dataset.csv"
    # Study window used by the article (Nov/2022 - Feb/2024).
    start: str = "2022-11-01"
    end: str = "2024-02-21"
    # Physical plausibility filters (same limits as the article).
    lhv_bounds: tuple[float, float] = (7000.0, 10500.0)
    pull_bounds: tuple[float, float] = (200.0, 1500.0)
    min_q_ng_mw: float = 5.0
    temp_bounds: tuple[float, float] = (200.0, 1750.0)
    # Gaps up to this many hours are linearly interpolated for slowly varying
    # tags (pull, bath/crown temperature); longer gaps stay missing.
    interp_limit_hours: float = 2.0
    # Rolling median (in samples, 30 min each) applied to the measured
    # temperature used as bath proxy, to reduce thermocouple noise before it
    # enters the physics residual.
    temp_smooth_samples: int = 5
    # Chronological split fractions (no shuffling across time -> no leakage).
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    # Sliding windows fed to the temporal backbone (12 h of history at 30-min
    # cadence).  Each window predicts the gas power of its *last* sample, and
    # windows are built inside each split, so nothing crosses a split boundary.
    window_length: int = 24
    window_stride: int = 1
    # v0.7.0: append three slow regime descriptors computed from the window
    # (booster duty cycle, pull relative to the window mean, bath temperature
    # relative to the window mean).  They are causal aggregates of the same
    # window the model already reads, so no future information is introduced.
    # Default False keeps v0.6.0 checkpoints reloadable.
    regime_features: bool = False


@dataclass
class ModelConfig:
    # Temporal backbone over the window: "tcn" (causal dilated convolutions) or
    # "gru" (causal recurrent).  Both read ``window_length`` samples and emit one
    # representation for the last sample.
    backbone: str = "tcn"
    tcn_channels: list[int] = field(default_factory=lambda: [32, 32, 32])
    tcn_kernel_size: int = 3
    gru_hidden: int = 48
    gru_layers: int = 1
    # Head applied to the backbone representation.
    hidden_layers: list[int] = field(default_factory=lambda: [32, 32])
    activation: str = "tanh"
    # Parametric physics heads.
    cp_mj_per_k: float = 1500.0  # glass bath heat capacity (MJ/K), prior
    # v0.7.0: identify C_p around that prior instead of imposing it (bounds in
    # ``LossConfig.cp_bounds``).  Default False keeps v0.6.0 reloadable.
    identify_cp: bool = False
    # Initial value of the electrical-boosting efficiency.  It is a learned
    # parameter (see ``LossConfig.eta_el_bounds``): the article assumes 1.0, but
    # in this plant the boosters heat the superstructure more than the bath, so
    # the data is allowed to pull the effective value down.
    eta_el: float = 1.0
    eta_c_init: float = 0.45
    h_u_init: float = 2000.0  # MJ/t, useful heat per tonne of glass
    q0_init: float = 8.0  # MW, structural losses (delivered-heat units)
    t_ref_c: float = 1150.0  # bath reference temperature for eta_c(T)
    dropout: float = 0.0


@dataclass
class LossConfig:
    # ``lambda_temp`` was removed in v0.5.0: the bath temperature is no longer
    # reconstructed by the network, so there is no temperature data loss.
    lambda_physics: float = 0.5
    lambda_bounds: float = 0.1
    # Physically plausible envelope for the identified parameters.
    eta_c_bounds: tuple[float, float] = (0.30, 0.60)
    h_u_bounds: tuple[float, float] = (1500.0, 3000.0)
    # Efficiency of the electrical boosters, identified instead of fixed: 1.0
    # would mean every MW of booster power displaces 1/eta_c MW of gas.
    eta_el_bounds: tuple[float, float] = (0.0, 1.0)
    # Narrow window around the literature prior: C_p is the parameter with the
    # largest effect on the residual and trades off against Q_0, so it is only
    # identifiable with a strong prior.
    cp_bounds: tuple[float, float] = (1200.0, 1800.0)


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    # The five physics scalars receive gradients that are orders of magnitude
    # smaller than the network weights (they act on every sample through a
    # slowly varying term), so they get their own learning rate.
    physics_lr_multiplier: float = 50.0
    seed: int = 42
    # Learning-rate schedule: cosine decay down to this fraction.
    lr_min_frac: float = 0.02
    eval_every: int = 5
    num_workers: int = 0
    # Checkpoint selection.  ``val_loss`` is the v0.6.0 behaviour; ``multiobjective``
    # adds a fixed penalty (MW) to checkpoints whose implied pull slope falls
    # outside the physical envelope, so plausibility participates in the choice.
    selection: str = "val_loss"
    selection_envelope_penalty_mw: float = 0.5


@dataclass
class TrackingConfig:
    tracking_uri: str = "http://127.0.0.1:5000"
    experiment: str = "pinn_gray_box"
    run_name: str = "pinn-v0.7.0"
    log_model: bool = True
    register_model: bool = False
    registered_model_name: str = "pinn_gray_box_furnace"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    output_dir: str = "artifacts/runs"

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Flatten to a nested dict (tuples serialised as lists)."""

        def conv(value: Any) -> Any:
            if is_dataclass(value):
                return {f.name: conv(getattr(value, f.name)) for f in fields(value)}
            if isinstance(value, (list, tuple)):
                return [conv(v) for v in value]
            return value

        return conv(self)

    def flat_params(self, prefix: str = "") -> dict[str, Any]:
        """Flatten to ``a.b.c`` keys, MLflow-param friendly."""
        out: dict[str, Any] = {}

        def walk(value: Any, path: str) -> None:
            if is_dataclass(value):
                for f in fields(value):
                    walk(getattr(value, f.name), f"{path}.{f.name}" if path else f.name)
            elif isinstance(value, (list, tuple)):
                out[path] = "x".join(str(v) for v in value) if path.endswith("layers") else str(list(value))
            else:
                out[path] = value

        walk(self, prefix)
        return out


def _apply(obj: Any, overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        if not hasattr(obj, key):
            raise KeyError(f"Unknown configuration key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply(current, value)
        else:
            setattr(obj, key, value)


def prune_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop keys that no longer exist in the current config schema.

    Used when reloading the config stored inside an old MLflow run: a field that
    was removed between versions (e.g. ``loss.lambda_temp`` in v0.5.0) must not
    break ``load_config``.
    """
    defaults = Config()
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if not hasattr(defaults, key):
            continue
        current = getattr(defaults, key)
        if is_dataclass(current) and isinstance(value, dict):
            out[key] = prune_payload(value)
        else:
            out[key] = value
    return out


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    *,
    prune: bool = False,
) -> Config:
    """Load ``configs/base.yaml`` (or ``path``) on top of the defaults.

    ``prune=True`` ignores unknown keys, for payloads produced by older versions.
    """
    cfg = Config()
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        _apply(cfg, raw)
    if prune and overrides:
        overrides = prune_payload(overrides)
    if overrides:
        _apply(cfg, overrides)
    return cfg
