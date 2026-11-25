"""Command-line interface: prepare / train / tune / test.

Examples
--------
    python -m pinn_gray_box.cli prepare
    python -m pinn_gray_box.cli train --config configs/base.yaml
    python -m pinn_gray_box.cli tune --grid configs/grid.yaml --train-best
    python -m pinn_gray_box.cli test --run-id <RUN_ID>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import __version__
from .config import Config, load_config
from .data import FEATURES, Standardizer, build_frame, temporal_split
from .evaluate import build_artifacts
from .model import PINNGrayBox
from .tracking import RunLogger, load_run, setup
from .train import make_windowed_tensors, train


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #
def prepare(cfg: Config):
    frame, diagnostics = build_frame(cfg.data)
    frames = temporal_split(frame, cfg.data)
    # The scaler is fitted on the training split only, then applied to all three.
    scaler = Standardizer.fit(frames["train"], FEATURES + ["q_ng_mw", "t_bath_c"])
    t0 = frame["ts"].min()
    tensors = {
        name: make_windowed_tensors(
            part, scaler, t0, cfg.data.window_length, cfg.data.window_stride
        )
        for name, part in frames.items()
    }
    diagnostics["windows"] = {name: len(t) for name, t in tensors.items()}
    return frame, frames, tensors, scaler, diagnostics


def build_model(cfg: Config, scaler: Standardizer) -> PINNGrayBox:
    model = PINNGrayBox(cfg.model)
    model.set_scalers(scaler.mean["q_ng_mw"], scaler.std["q_ng_mw"])
    return model


def _dump_config(cfg: Config, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")


def _fmt(metrics: dict[str, float]) -> str:
    keys = [
        "test_rmse_mw",
        "test_mae_mw",
        "test_r2_mw",
        "test_baseline_rmse_mw",
        "test_rmse_improvement_vs_baseline_pct",
        "implied_pull_slope_gj_per_t",
        "eta_c_at_median_bath",
        "h_u_mj_per_t",
        "test_physics_rmse_mw",
    ]
    lines = []
    for k in keys:
        if k in metrics:
            lines.append(f"  {k:42s} {metrics[k]:9.4f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Training (shared by ``train``, ``tune`` and ``test``)
# --------------------------------------------------------------------------- #
def run_training(cfg: Config, logger: RunLogger, verbose: bool = True):
    frame, frames, tensors, scaler, diagnostics = prepare(cfg)

    logger.dataset(frames["train"], "split_train")
    logger.dataset(frames["val"], "split_val")
    logger.dataset(frames["test"], "split_test")

    # Seed before building the model: ``cfg.train.seed`` must control the weight
    # initialisation too, otherwise two runs with the same config differ.
    torch.manual_seed(cfg.train.seed)
    model = build_model(cfg, scaler)
    logger.metrics({"model/n_parameters": model.n_parameters()}, step=0)
    logger.params(
        {
            "model/backbone": cfg.model.backbone,
            "data/window_length": cfg.data.window_length,
            "data/window_stride": cfg.data.window_stride,
            "data/train_windows": len(tensors["train"]),
            "physics/derivative": "finite_difference(measured T_bath)",
        }
    )

    def on_epoch(epoch: int, train_sums: dict[str, float], val) -> None:
        logger.metrics(train_sums, step=epoch, prefix="train/")
        logger.metrics(val.as_dict(), step=epoch, prefix="val/")
        if verbose and (epoch % max(cfg.train.eval_every * 4, 1) == 0):
            print(
                f"  epoch {epoch:4d} | data {train_sums['loss_data']:.4f} "
                f"| phys {train_sums['loss_physics']:.4f} | val RMSE {val.rmse_mw:.3f} MW"
            )

    history, best_state, best_val = train(
        model, tensors["train"], tensors["val"], cfg, log_epoch=on_epoch
    )

    run_dir = Path(cfg.output_dir) / (logger.run_id or "local")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "scaler": scaler.to_json(),
            "config": cfg.to_dict(),
            "t0": str(frame["ts"].min()),
        },
        checkpoint,
    )
    scaler.save(run_dir / "scaler.json")

    eval_dir = run_dir / "evaluation"
    metrics = build_artifacts(model, tensors, frames, cfg, history, eval_dir)
    metrics["val_best_loss_total"] = best_val.loss_total
    logger.metrics(metrics)
    logger.artifacts(run_dir)
    logger.model(model, scaler, checkpoint)

    print("\nIdentified model and test metrics:" + "\n" + _fmt(metrics))
    if logger.run_id:
        print(f"\nMLflow run ID: {logger.run_id}")
    return model, metrics, history


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_prepare(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    frame, frames, tensors, scaler, diagnostics = prepare(cfg)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    print(json.dumps(diagnostics, indent=2, default=str))
    print(f"\n{len(frame)} samples written to {out}")
    print({k: len(v) for k, v in frames.items()})


def cmd_train(args: argparse.Namespace) -> None:
    overrides = {}
    if args.epochs:
        overrides["train"] = {"epochs": args.epochs}
    cfg = load_config(args.config, overrides)
    if args.run_name:
        cfg.tracking.run_name = args.run_name
    with RunLogger(
        cfg, enabled=not args.no_mlflow, tags={"stage": "train", "version": f"v{__version__}"}
    ) as logger:
        run_training(cfg, logger)


def cmd_tune(args: argparse.Namespace) -> None:
    base_cfg = load_config(args.config)
    with open(args.grid, "r", encoding="utf-8") as fh:
        grid = yaml.safe_load(fh)
    trials = grid.get("trials", [])
    if not trials:
        raise SystemExit(f"No trials found in {args.grid}")
    epochs = args.epochs or grid.get("epochs")
    base_cfg.tracking.run_name = args.run_name or "tuning"

    results = []
    with RunLogger(
        base_cfg, enabled=not args.no_mlflow, tags={"stage": "tuning", "version": f"v{__version__}"}
    ) as parent:
        for trial in trials:
            name = trial.get("name", f"trial{len(results)}")
            overrides = {k: v for k, v in trial.items() if k != "name"}
            if epochs:
                overrides.setdefault("train", {})["epochs"] = epochs
            cfg = load_config(args.config, overrides)
            cfg.tracking.run_name = name
            print(f"\n=== trial {name} ===")
            with RunLogger(
                cfg,
                enabled=parent.enabled,
                run_name=name,
                nested=True,
                tags={"trial": name, "version": f"v{__version__}"},
            ) as run:
                _, metrics, history = run_training(cfg, run, verbose=args.verbose)
            results.append(
                {
                    "name": name,
                    "val_rmse_mw": metrics["val_rmse_mw"],
                    "test_rmse_mw": metrics["test_rmse_mw"],
                    "val_loss_total": metrics["val_best_loss_total"],
                    "implied_pull_slope_gj_per_t": metrics["implied_pull_slope_gj_per_t"],
                    "overrides": overrides,
                    "run_id": run.run_id,
                }
            )

        best = min(results, key=lambda r: r["val_rmse_mw"])
        parent.metrics({f"trial/{r['name']}/val_rmse_mw": r["val_rmse_mw"] for r in results})
        parent.metrics({"best_val_rmse_mw": best["val_rmse_mw"]})
        if parent.enabled and parent.run_id:
            import mlflow

            mlflow.set_tag("best_trial", best["name"])
            mlflow.log_dict({"trials": results, "best": best}, "tuning/trials.json")

    out_dir = Path(base_cfg.output_dir) / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trials.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    best_cfg = load_config(args.config, best["overrides"])
    best_cfg.tracking.run_name = f"best-{best['name']}"
    _dump_config(best_cfg, out_dir / "best_config.yaml")

    print("\nTuning summary (sorted by validation RMSE):")
    for r in sorted(results, key=lambda r: r["val_rmse_mw"]):
        print(f"  {r['name']:28s} val RMSE {r['val_rmse_mw']:7.3f} MW | test RMSE {r['test_rmse_mw']:7.3f} MW")
    print(f"\nBest trial: {best['name']} -> {out_dir / 'best_config.yaml'}")

    if args.train_best:
        print("\nTraining the best configuration...")
        best_cfg.train.epochs = args.final_epochs or base_cfg.train.epochs
        with RunLogger(
            best_cfg,
            enabled=not args.no_mlflow,
            tags={"stage": "final", "trial": best["name"], "version": f"v{__version__}"},
        ) as logger:
            run_training(best_cfg, logger)


def cmd_test(args: argparse.Namespace) -> None:
    setup(load_config(args.config))
    model, scaler_payload, config_payload = load_run(args.run_id)
    cfg = load_config(None, config_payload, prune=True)
    scaler = Standardizer.from_json(scaler_payload)

    frame, frames, tensors, _, _ = prepare(cfg)
    cfg.tracking.run_name = f"test-{args.run_id[:8]}"
    with RunLogger(
        cfg,
        enabled=not args.no_mlflow,
        tags={"stage": "test", "source_run": args.run_id, "version": f"v{__version__}"},
    ) as logger:
        run_dir = Path(cfg.output_dir) / (logger.run_id or f"test-{args.run_id[:8]}")
        history = {"epoch": [0], "loss_total": [0.0], "loss_data": [0.0], "loss_physics": [0.0],
                   "loss_bounds": [0.0], "val_loss_total": [0.0], "rmse_mw": [0.0]}
        metrics = build_artifacts(model, tensors, frames, cfg, history, run_dir / "evaluation")
        logger.metrics(metrics)
        logger.artifacts(run_dir)
        print("Test metrics:" + "\n" + _fmt(metrics))


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=f"PINN gray-box model for the float glass furnace (v{__version__})"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prepare = sub.add_parser("prepare", help="build the cleaned dataset and print diagnostics")
    p_prepare.add_argument("--config", default="configs/base.yaml")
    p_prepare.add_argument("--output", default="data/processados/pinn_v1_dataset.parquet")
    p_prepare.set_defaults(func=cmd_prepare)

    p_train = sub.add_parser("train", help="train one model and log it to MLflow")
    p_train.add_argument("--config", default="configs/base.yaml")
    p_train.add_argument("--run-name", default=None)
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--no-mlflow", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_tune = sub.add_parser("tune", help="run the hyperparameter grid, pick the best validation run")
    p_tune.add_argument("--config", default="configs/base.yaml")
    p_tune.add_argument("--grid", default="configs/grid.yaml")
    p_tune.add_argument("--epochs", type=int, default=None, help="epochs per trial")
    p_tune.add_argument("--final-epochs", type=int, default=None)
    p_tune.add_argument("--run-name", default=None)
    p_tune.add_argument("--train-best", action="store_true")
    p_tune.add_argument("--verbose", action="store_true")
    p_tune.add_argument("--no-mlflow", action="store_true")
    p_tune.set_defaults(func=cmd_tune)

    p_test = sub.add_parser("test", help="re-evaluate a trained run on the test split")
    p_test.add_argument("--run-id", required=True)
    p_test.add_argument("--config", default="configs/base.yaml")
    p_test.add_argument("--no-mlflow", action="store_true")
    p_test.set_defaults(func=cmd_test)

    args = parser.parse_args(argv)
    torch.manual_seed(0)
    np.random.seed(0)
    os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts/.matplotlib").absolute()))
    args.func(args)


if __name__ == "__main__":
    main()
