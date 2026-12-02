"""Command-line interface: prepare / train / tune / test / walkforward / ensemble.

Examples
--------
    python -m pinn_gray_box.cli prepare
    python -m pinn_gray_box.cli train --config configs/base.yaml
    python -m pinn_gray_box.cli tune --grid configs/grid.yaml --train-best
    python -m pinn_gray_box.cli test --run-id <RUN_ID>
    python -m pinn_gray_box.cli walkforward --folds 4 --epochs 150
    python -m pinn_gray_box.cli ensemble --seeds 42,43,44,45,46 --epochs 150
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import __version__
from .config import Config, load_config
from .data import FEATURES, Standardizer, build_frame, temporal_split
from .evaluate import (
    build_artifacts,
    fit_graybox_baseline,
    identified_parameters,
    baseline_predict,
    predict,
)
from .model import PINNGrayBox
from .tracking import RunLogger, load_run, setup
from .train import make_windowed_tensors, train
from .uncertainty import ensemble_report, ensemble_stats, parameter_summary
from .walkforward import fold_frames, make_folds, regime_profile, summarize_folds


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #
@dataclass
class Prepared:
    """Everything a training run needs, so folds can build it from their slices."""

    frame: pd.DataFrame
    frames: dict[str, pd.DataFrame]
    tensors: dict[str, object]
    scaler: Standardizer
    diagnostics: dict[str, object]


def _window_split(
    frames: dict[str, pd.DataFrame], cfg: Config, t0: pd.Timestamp
) -> tuple[dict[str, object], Standardizer]:
    """Fit the scaler on the training block and window each block separately."""
    scaler = Standardizer.fit(frames["train"], FEATURES + ["q_ng_mw", "t_bath_c"])
    tensors = {
        name: make_windowed_tensors(
            part,
            scaler,
            t0,
            cfg.data.window_length,
            cfg.data.window_stride,
            regime_features=cfg.data.regime_features,
        )
        for name, part in frames.items()
    }
    return tensors, scaler


def prepare(cfg: Config) -> Prepared:
    frame, diagnostics = build_frame(cfg.data)
    frames = temporal_split(frame, cfg.data)
    tensors, scaler = _window_split(frames, cfg, frame["ts"].min())
    diagnostics["windows"] = {name: len(t) for name, t in tensors.items()}
    return Prepared(frame, frames, tensors, scaler, diagnostics)


def prepared_from_frames(cfg: Config, frame: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> Prepared:
    """Build a ``Prepared`` bundle from an arbitrary (e.g. walk-forward) split."""
    tensors, scaler = _window_split(frames, cfg, frame["ts"].min())
    return Prepared(frame, frames, tensors, scaler, {"walkforward": True})


def build_model(cfg: Config, scaler: Standardizer, input_dim: int = len(FEATURES)) -> PINNGrayBox:
    model = PINNGrayBox(cfg.model, input_dim=input_dim)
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
        "val_rmse_mw",
        "val_selection_score_mw",
        "implied_pull_slope_gj_per_t",
        "eta_c_at_median_bath",
        "h_u_mj_per_t",
        "eta_el",
        "cp_mj_per_k",
        "test_physics_rmse_mw",
    ]
    lines = []
    for k in keys:
        if k in metrics:
            lines.append(f"  {k:42s} {metrics[k]:9.4f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Training (shared by ``train``, ``tune``, ``test`` and ``walkforward``)
# --------------------------------------------------------------------------- #
def run_training(
    cfg: Config,
    logger: RunLogger,
    prepared: Prepared | None = None,
    verbose: bool = True,
):
    prepared = prepared or prepare(cfg)
    frame, frames, tensors, scaler = (
        prepared.frame,
        prepared.frames,
        prepared.tensors,
        prepared.scaler,
    )

    logger.dataset(frames["train"], "split_train")
    logger.dataset(frames["val"], "split_val")
    logger.dataset(frames["test"], "split_test")

    input_dim = int(tensors["train"].x.shape[-1])
    # Seed before building the model: ``cfg.train.seed`` must control the weight
    # initialisation too, otherwise two runs with the same config differ.
    torch.manual_seed(cfg.train.seed)
    model = build_model(cfg, scaler, input_dim)
    logger.metrics({"model/n_parameters": model.n_parameters()}, step=0)
    logger.params(
        {
            "model/backbone": cfg.model.backbone,
            "model/input_dim": input_dim,
            "model/identify_cp": cfg.model.identify_cp,
            "data/window_length": cfg.data.window_length,
            "data/window_stride": cfg.data.window_stride,
            "data/regime_features": cfg.data.regime_features,
            "data/train_windows": len(tensors["train"]),
            "train/selection": cfg.train.selection,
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
            "input_dim": input_dim,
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
    prepared = prepare(cfg)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    prepared.frame.to_parquet(out, index=False)
    print(json.dumps(prepared.diagnostics, indent=2, default=str))
    print(f"\n{len(prepared.frame)} samples written to {out}")
    print({k: len(v) for k, v in prepared.frames.items()})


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
                    "val_selection_score_mw": metrics["val_selection_score_mw"],
                    "test_rmse_mw": metrics["test_rmse_mw"],
                    "test_bias_mw": metrics["test_bias_mw"],
                    "implied_pull_slope_gj_per_t": metrics["implied_pull_slope_gj_per_t"],
                    "eta_el": metrics["eta_el"],
                    "cp_mj_per_k": metrics["cp_mj_per_k"],
                    "eta_c_at_median_bath": metrics["eta_c_at_median_bath"],
                    "val_loss_total": metrics["val_best_loss_total"],
                    "overrides": overrides,
                    "run_id": run.run_id,
                }
            )

        # Multi-objective selection: validation accuracy plus the plausibility
        # penalty (configs set ``train.selection``).  Falls back to plain val RMSE
        # when the score is identical to it.
        best = min(results, key=lambda r: (r["val_selection_score_mw"], r["val_rmse_mw"]))
        parent.metrics({f"trial/{r['name']}/val_rmse_mw": r["val_rmse_mw"] for r in results})
        parent.metrics({f"trial/{r['name']}/val_selection_score_mw": r["val_selection_score_mw"] for r in results})
        parent.metrics(
            {
                "best_val_rmse_mw": best["val_rmse_mw"],
                "best_val_selection_score_mw": best["val_selection_score_mw"],
            }
        )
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

    print("\nTuning summary (sorted by validation selection score):")
    for r in sorted(results, key=lambda r: (r["val_selection_score_mw"], r["val_rmse_mw"])):
        print(
            f"  {r['name']:28s} val {r['val_rmse_mw']:7.3f} MW | "
            f"score {r['val_selection_score_mw']:7.3f} | test {r['test_rmse_mw']:7.3f} MW | "
            f"bias {r['test_bias_mw']:+6.2f} | slope {r['implied_pull_slope_gj_per_t']:.3f}"
        )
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

    prepared = prepare(cfg)
    cfg.tracking.run_name = f"test-{args.run_id[:8]}"
    with RunLogger(
        cfg,
        enabled=not args.no_mlflow,
        tags={"stage": "test", "source_run": args.run_id, "version": f"v{__version__}"},
    ) as logger:
        run_dir = Path(cfg.output_dir) / (logger.run_id or f"test-{args.run_id[:8]}")
        history = {
            "epoch": [0],
            "loss_total": [0.0],
            "loss_data": [0.0],
            "loss_physics": [0.0],
            "loss_bounds": [0.0],
            "val_loss_total": [0.0],
            "rmse_mw": [0.0],
        }
        metrics = build_artifacts(model, prepared.tensors, prepared.frames, cfg, history, run_dir / "evaluation")
        logger.metrics(metrics)
        logger.artifacts(run_dir)
        print("Test metrics:" + "\n" + _fmt(metrics))


def _fold_metric_row(fold, metrics: dict[str, float], profile: dict[str, dict[str, float]]) -> dict[str, float]:
    row: dict[str, float] = {"fold": float(fold.index)}
    for key in (
        "test_rmse_mw",
        "test_mae_mw",
        "test_bias_mw",
        "test_r2_mw",
        "test_physics_rmse_mw",
        "test_baseline_rmse_mw",
        "test_rmse_improvement_vs_baseline_pct",
        "val_rmse_mw",
        "val_selection_score_mw",
        "implied_pull_slope_gj_per_t",
        "eta_el",
        "cp_mj_per_k",
        "eta_c_at_median_bath",
        "h_u_mj_per_t",
        "test_n_windows",
    ):
        if key in metrics:
            row[key] = float(metrics[key])
    for split in ("train", "val", "test"):
        for key, value in profile.get(split, {}).items():
            row[f"{split}_{key}"] = float(value)
    return row


def cmd_walkforward(args: argparse.Namespace) -> None:
    overrides = {}
    if args.epochs:
        overrides["train"] = {"epochs": args.epochs}
    base_cfg = load_config(args.config, overrides)
    base_cfg.tracking.run_name = args.run_name or "walkforward-v0.7.0"

    prepared = prepare(base_cfg)
    folds = make_folds(
        len(prepared.frame),
        n_folds=args.folds,
        initial_train_frac=args.initial_train_frac,
        embargo=args.embargo,
    )
    print(f"{len(prepared.frame)} rows -> {len(folds)} purged walk-forward folds")

    # One directory per protocol run: the v0.7.0 recipe and the v0.6.0 control are
    # compared on identical folds, so they must not overwrite each other.
    slug = (args.run_name or base_cfg.tracking.run_name).replace("/", "-")
    out_dir = Path(base_cfg.output_dir) / "walkforward" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float]] = []

    with RunLogger(
        base_cfg,
        enabled=not args.no_mlflow,
        tags={"stage": "walkforward", "version": f"v{__version__}"},
    ) as parent:
        parent.params({"walkforward/folds": len(folds), "walkforward/embargo": args.embargo})
        for fold in folds:
            frames = fold_frames(prepared.frame, fold)
            cfg = load_config(args.config, overrides)
            cfg.train.seed = base_cfg.train.seed + fold.index
            cfg.tracking.run_name = f"wf-fold{fold.index}"
            cfg.tracking.log_model = False  # keep fold runs light; the final run logs the model
            print(
                f"\n=== fold {fold.index}: train {fold.train[1]} rows | "
                f"val {fold.val[1] - fold.val[0]} | test {fold.test[1] - fold.test[0]} ==="
            )
            with RunLogger(
                cfg,
                enabled=parent.enabled,
                run_name=cfg.tracking.run_name,
                nested=True,
                tags={"stage": "walkforward", "fold": str(fold.index), "version": f"v{__version__}"},
            ) as run:
                _, metrics, _ = run_training(
                    cfg, run, prepared=prepared_from_frames(cfg, prepared.frame, frames)
                )
            profile = regime_profile(frames)
            row = _fold_metric_row(fold, metrics, profile)
            rows.append(row)
            parent.metrics({f"fold/{fold.index}/{k}": v for k, v in metrics.items() if k.startswith("test_")})

        summary = summarize_folds(rows)
        parent.metrics(summary)
        frame_rows = pd.DataFrame(rows).sort_values("fold")
        frame_rows.to_csv(out_dir / "folds.csv", index=False)
        payload = {
            "protocol": {
                "n_folds": len(folds),
                "initial_train_frac": args.initial_train_frac,
                "embargo_samples": args.embargo,
                "embargo_hours": args.embargo * 0.5,
                "selection": base_cfg.train.selection,
                "regime_features": base_cfg.data.regime_features,
                "cp_identified": base_cfg.model.identify_cp,
            },
            "summary": summary,
            "folds": rows,
        }
        (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        if parent.enabled and parent.run_id:
            import mlflow

            mlflow.log_artifact(str(out_dir / "summary.json"), artifact_path="reports")
            mlflow.log_artifact(str(out_dir / "folds.csv"), artifact_path="reports")

    print("\nWalk-forward summary:")
    for key in (
        "test_rmse_mw_mean",
        "test_rmse_mw_std",
        "test_bias_mw_mean",
        "test_physics_rmse_mw_mean",
        "test_rmse_improvement_vs_baseline_pct_mean",
        "test_boost_on_fraction_mean",
        "implied_pull_slope_gj_per_t_mean",
        "cp_mj_per_k_mean",
    ):
        if key in summary:
            print(f"  {key:46s} {summary[key]:9.4f}")
    print(f"\nArtefatos: {out_dir}")


def cmd_ensemble(args: argparse.Namespace) -> None:
    overrides = {}
    if args.epochs:
        overrides["train"] = {"epochs": args.epochs}
    cfg = load_config(args.config, overrides)
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    if len(seeds) < 2:
        raise SystemExit("ensemble needs at least two seeds")
    cfg.tracking.run_name = args.run_name or "ensemble-v0.7.0"

    prepared = prepare(cfg)
    test = prepared.tensors["test"]
    y_test = test.q_mw.numpy()
    input_dim = int(prepared.tensors["train"].x.shape[-1])
    t_median = float(prepared.frames["train"]["t_bath_c"].median())

    member_preds: list[np.ndarray] = []
    member_params: dict[str, list[float]] = {}
    member_rows: list[dict[str, float]] = []

    with RunLogger(
        cfg,
        enabled=not args.no_mlflow,
        tags={"stage": "ensemble", "version": f"v{__version__}"},
    ) as logger:
        logger.params({"ensemble/seeds": args.seeds, "ensemble/n_members": len(seeds)})
        for seed in seeds:
            cfg.train.seed = seed
            torch.manual_seed(seed)
            model = build_model(cfg, prepared.scaler, input_dim)
            print(f"\n=== ensemble member seed={seed} ===")
            history, _, best_val = train(
                model, prepared.tensors["train"], prepared.tensors["val"], cfg
            )
            pred = predict(model, test)["q_hat_mw"]
            member_preds.append(pred)
            params = identified_parameters(model, t_median)
            for key, value in params.items():
                if isinstance(value, (int, float)):
                    member_params.setdefault(key, []).append(float(value))
            rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
            member_rows.append(
                {
                    "seed": seed,
                    "rmse_mw": rmse,
                    "val_rmse_mw": best_val.rmse_mw,
                    "eta_c_at_median_bath": params["eta_c_at_median_bath"],
                    "h_u_mj_per_t": params["h_u_mj_per_t"],
                    "eta_el": params["eta_el"],
                    "cp_mj_per_k": params["cp_mj_per_k"],
                    "implied_pull_slope_gj_per_t": params["implied_pull_slope_gj_per_t"],
                }
            )
            print(f"  test RMSE {rmse:.3f} MW | val RMSE {best_val.rmse_mw:.3f} MW")
            logger.metrics(
                {
                    f"seed{seed}/test_rmse_mw": rmse,
                    f"seed{seed}/val_rmse_mw": best_val.rmse_mw,
                    f"seed{seed}/eta_el": params["eta_el"],
                    f"seed{seed}/cp_mj_per_k": params["cp_mj_per_k"],
                    f"seed{seed}/implied_pull_slope_gj_per_t": params["implied_pull_slope_gj_per_t"],
                }
            )

        predictions = np.vstack(member_preds)
        report = ensemble_report(y_test, predictions)
        stats = ensemble_stats(predictions)
        params_summary = parameter_summary(member_params)
        logger.metrics(report)

        coef = fit_graybox_baseline(prepared.frames["train"])
        baseline = baseline_predict(prepared.frames["test"].iloc[np.asarray(test.row_index.numpy())], coef)
        report["baseline_rmse_mw"] = float(np.sqrt(np.mean((baseline - y_test) ** 2)))

        run_dir = Path(cfg.output_dir) / (logger.run_id or "ensemble")
        out_dir = run_dir / "ensemble"
        out_dir.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(
            {
                "ts": test.timestamps,
                "q_measured_mw": y_test,
                "q_ensemble_mean_mw": stats["mean"],
                "q_ensemble_std_mw": stats["std"],
                "q_lo90_mw": stats["lo90"],
                "q_hi90_mw": stats["hi90"],
                "inside_90": ((y_test >= stats["lo90"]) & (y_test <= stats["hi90"])).astype(int),
                "q_baseline_mw": baseline,
                "pull_tph": test.pull_tph.numpy(),
                "p_b_mw": test.p_b_mw.numpy(),
            }
        )
        for seed, pred in zip(seeds, member_preds):
            table[f"q_seed{seed}_mw"] = pred
        table.to_csv(out_dir / "test_ensemble.csv", index=False)
        payload = {
            "seeds": seeds,
            "metrics": report,
            "members": member_rows,
            "parameters": params_summary,
            "config": cfg.to_dict(),
        }
        (out_dir / "ensemble_summary.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        logger.artifacts(run_dir)

    print("\nEnsemble summary:")
    for key, value in report.items():
        print(f"  {key:34s} {value:9.4f}")
    print("\nIdentified parameters across members:")
    for name, stat in params_summary.items():
        print(f"  {name:32s} {stat['mean']:9.4f} +- {stat['std']:.4f}")
    print(f"\nArtefatos: {out_dir}")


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

    p_wf = sub.add_parser(
        "walkforward", help="train purged expanding-origin folds and aggregate their metrics"
    )
    p_wf.add_argument("--config", default="configs/base.yaml")
    p_wf.add_argument("--folds", type=int, default=4)
    p_wf.add_argument("--initial-train-frac", type=float, default=0.5)
    p_wf.add_argument("--embargo", type=int, default=6, help="purge between blocks, in samples")
    p_wf.add_argument("--epochs", type=int, default=None)
    p_wf.add_argument("--run-name", default=None)
    p_wf.add_argument("--no-mlflow", action="store_true")
    p_wf.set_defaults(func=cmd_walkforward)

    p_ens = sub.add_parser("ensemble", help="train a seed ensemble and report its uncertainty")
    p_ens.add_argument("--config", default="configs/base.yaml")
    p_ens.add_argument("--seeds", default="42,43,44,45,46")
    p_ens.add_argument("--epochs", type=int, default=None)
    p_ens.add_argument("--run-name", default=None)
    p_ens.add_argument("--no-mlflow", action="store_true")
    p_ens.set_defaults(func=cmd_ensemble)

    args = parser.parse_args(argv)
    torch.manual_seed(0)
    np.random.seed(0)
    os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts/.matplotlib").absolute()))
    args.func(args)


if __name__ == "__main__":
    main()
