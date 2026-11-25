"""MLflow tracking helpers.

The tracking server is expected to be already running (the project uses an
external one at ``http://127.0.0.1:5000`` with a Postgres backend store and
artifacts on S3).  The URI can be overridden with the ``MLFLOW_TRACKING_URI``
environment variable, which takes precedence over the YAML configuration.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import mlflow.pytorch
import pandas as pd
import torch

from .config import Config
from .model import PINNGrayBox


def setup(cfg: Config) -> str:
    """Point MLflow at the active server and select the experiment."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", cfg.tracking.tracking_uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.tracking.experiment)
    return uri


def log_config(cfg: Config) -> None:
    params = cfg.flat_params()
    # MLflow params must be scalars or short strings.
    mlflow.log_params({k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in params.items()})


def log_dataset(frame: pd.DataFrame, name: str = "dataset") -> None:
    """Log a compact profile of the split instead of the whole frame."""
    profile = {
        "rows": int(len(frame)),
        "start": str(frame["ts"].min()),
        "end": str(frame["ts"].max()),
        "median_q_ng_mw": float(frame["q_ng_mw"].median()),
        "median_pull_tph": float(frame["pull_tph"].median()),
        "median_t_bath_c": float(frame["t_bath_c"].median()),
        "median_p_b_mw": float(frame["p_b_mw"].median()),
    }
    mlflow.log_dict(profile, f"{name}_profile.json")


def log_model(
    model: PINNGrayBox,
    scaler,
    cfg: Config,
    checkpoint: Path,
    artifact_path: str = "model",
) -> None:
    """Log the trained network together with the scaler needed to reload it."""
    if not cfg.tracking.log_model:
        return
    # ``pickle`` rather than the traced ``pt2`` format: the forward pass needs a
    # dict of physical inputs and an autograd branch, so the graph cannot be
    # traced from an input example.  The state_dict is logged alongside it.
    mlflow.pytorch.log_model(
        model,
        artifact_path=artifact_path,
        serialization_format="pickle",
        pip_requirements=["torch", "numpy", "pinn-gray-box"],
        registered_model_name=cfg.tracking.registered_model_name if cfg.tracking.register_model else None,
    )
    mlflow.log_dict(scaler.to_json(), "scaler.json")
    mlflow.log_dict(cfg.to_dict(), "config.json")
    mlflow.log_artifact(str(checkpoint), artifact_path="checkpoints")


def log_metrics(metrics: dict[str, float], step: int | None = None, prefix: str = "") -> None:
    clean = {}
    for key, value in metrics.items():
        try:
            fvalue = float(value)
        except (TypeError, ValueError):
            continue
        if fvalue == fvalue and abs(fvalue) != float("inf"):  # drop NaN/inf
            clean[f"{prefix}{key}"] = fvalue
    if clean:
        mlflow.log_metrics(clean, step=step)


def log_run_summary(path: Path) -> None:
    mlflow.log_artifact(str(path), artifact_path="reports")
    if path.exists():
        mlflow.log_dict(json.loads(path.read_text(encoding="utf-8")), "reports/run_summary.json")


def log_artifacts(directory: Path) -> None:
    for subdir in ("evaluation", "reports"):
        candidate = directory / subdir
        if candidate.exists():
            mlflow.log_artifacts(str(candidate), artifact_path=subdir)


class RunLogger:
    """Context manager that is a no-op when tracking is disabled (``--no-mlflow``)."""

    def __init__(
        self,
        cfg: Config,
        *,
        enabled: bool = True,
        run_name: str | None = None,
        nested: bool = False,
        tags: dict[str, str] | None = None,
    ):
        self.cfg = cfg
        self.enabled = enabled
        self.run_name = run_name or cfg.tracking.run_name
        self.nested = nested
        self.tags = tags or {}
        self.run_id: str | None = None

    def __enter__(self) -> "RunLogger":
        if not self.enabled:
            return self
        setup(self.cfg)
        run = mlflow.start_run(run_name=self.run_name, nested=self.nested, tags=self.tags)
        self.run_id = run.info.run_id
        log_config(self.cfg)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.enabled:
            mlflow.end_run()

    def metrics(self, values: dict[str, float], step: int | None = None, prefix: str = "") -> None:
        if self.enabled:
            log_metrics(values, step=step, prefix=prefix)

    def params(self, values: dict[str, object]) -> None:
        """Log extra run parameters discovered after the config was logged."""
        if self.enabled:
            cleaned = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in values.items()}
            mlflow.log_params(cleaned)

    def artifacts(self, directory: Path) -> None:
        if self.enabled:
            log_artifacts(directory)

    def model(self, model: PINNGrayBox, scaler, checkpoint: Path) -> None:
        if self.enabled:
            log_model(model, scaler, self.cfg, checkpoint)

    def dataset(self, frame: pd.DataFrame, name: str) -> None:
        if self.enabled:
            log_dataset(frame, name)


def load_run(run_id: str) -> tuple[PINNGrayBox, dict, dict]:
    """Reload a model and its metadata from MLflow for post-hoc testing."""
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    model.eval()
    scaler_payload = json.loads(Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="scaler.json")).read_text())
    config_payload = json.loads(Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="config.json")).read_text())
    return model, scaler_payload, config_payload
