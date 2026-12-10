"""Train Deviator, or a literature baseline, on one local-edit benchmark (B1 plate, B3 heat sink, B4 beam).

    python benchmark_data.py bundle --root $DATA --benchmark B4          # once, after new runs
    python train_benchmark_history.py --bundle $DATA/training/B4_bundle.npz --device cuda
    python train_benchmark_history.py --bundle ... --model transolver --model-options '{"n_layers": 4}'

The models, their options and the optimisation are the hood's (train_mesh_impact_history.py,
same MODEL_DEFAULTS and --model choices); only the data differ (benchmark_data.py): the
design's mesh (2D, z = 0) and load point in, its main curve on 101 points out; Deviator's
edit tokens are the moved boundary nodes (the baselines read no change nodes). The curve's x
is given as progress x / x_end in [0, 1], and the Fourier time features default to 0.5-16
cycles per curve (the hood's 20-640 Hz over its 25 ms).

Splits come from the campaign plan: train; validation (model selection); test (B3/B4 also at two
load positions no training design is solved at); ood_combo (3 features), ood_extent (sizes past
the training ranges) and siblings (size sweeps) are evaluation sets only. The base design's true
curves are the reference the edit effects are measured from, never an input; with
--train-on-base-design its runs are also training runs.

Outputs (--output-dir): config.json, splits.json, scalers.joblib, prediction_times.npy,
design_change_nodes.npz (Deviator), mesh_graph_edges.npz (MeshGraphNet), the best-validation
and last checkpoints, training_history.*, and for
each checkpoint benchmark_metrics.json (benchmark_metrics.py) and predictions.npz (every
evaluated run's true and predicted curve; last checkpoint in last_checkpoint/).
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import wandb

from benchmark_data import (
    BASE_DESIGN_ID, EVALUATION_SPLITS, BenchmarkBundle, base_reference, benchmark_splits, change_detector,
    design_changes, load_benchmark_data,
)
from benchmark_metrics import nearest_design_curves, sibling_sweeps, split_scores
from baseline_models import GRAPH_FILE, register_mesh_graphs
from deviator import DETECTOR_FILE, TABLE_FILE, change_displacement_rms, register_design_changes
from mesh_neighborhood import NeighborGraphCache
from train_mesh_impact_history import (
    ARCHITECTURE_NAMES, CONFIG_FORMAT_VERSION, MODEL_DEFAULTS, add_model_arguments, apply_model_arguments,
    build_model, export_training_history_plot, initialize_wandb, model_kwargs, model_title, parse_bool, write_json,
)
from utils.utils import (
    CHECKPOINT_NAME, LAST_CHECKPOINT_NAME, Config, DataPreprocessor, Evaluator, HoodImpactDataset, Trainer,
    collate_fn, set_seed,
)

# The hood's options, with the time band in cycles per curve (progress 0-1 is the "time").
BENCHMARK_MODEL_DEFAULTS = {**MODEL_DEFAULTS, "fourier_min_frequency_hz": 0.5, "fourier_max_frequency_hz": 16.0}
TRAIN_EVAL_RUNS = 2048


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True, help="<root>/training/<B>_bundle.npz (benchmark_data.py bundle)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-on-base-design", type=parse_bool, default=False, metavar="{true,false}")
    parser.add_argument("--max-runs-per-split", type=int,
                        help="Keep a fixed random subset of each split's runs (quick runs and tests).")
    parser.add_argument("--train-eval-runs", type=int, default=TRAIN_EVAL_RUNS,
                        help="Training runs scored after training (a fixed random subset).")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    parser.add_argument("--detect-workers", type=int, default=8,
                        help="Processes for Deviator's change-node detector when the bundle's cached tokens cannot "
                             "be used.")
    add_model_arguments(parser, BENCHMARK_MODEL_DEFAULTS)
    parser.add_argument("--output-dir")
    parser.add_argument("--wandb-mode", choices=["disabled", "offline", "online"],
                        default=os.environ.get("WANDB_MODE") or "online")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT") or "local-edit-benchmarks")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY") or None)
    parser.add_argument("--run-name")
    args = parser.parse_args(argv)
    if args.wandb_mode not in ("disabled", "offline", "online"):
        parser.error("WANDB_MODE must be disabled, offline, or online")
    apply_model_arguments(args, parser, sys.argv[1:] if argv is None else argv)
    return args


def fit_scalers(preprocessor, bundle, data, splits):
    """Train-only scalers. The mesh scaler sees each training design once (not once per run)."""
    index_of = {run: i for i, run in enumerate(data["run_numbers"])}
    rows = [index_of[run] for run in splits["train"]["run_numbers"]]
    for design in sorted({int(data["design_ids"][i]) for i in rows}):
        preprocessor.mesh_scaler.partial_fit(bundle.mesh(design))
    preprocessor.indentor_scaler.fit(data["indentor_positions"][rows])
    preprocessor.time_scaler.fit(bundle.progress.reshape(-1, 1))
    preprocessor.accel_scaler.fit(np.concatenate([data["accelerations"][i] for i in rows]).reshape(-1, 1))


def dataset(data, preprocessor, run_numbers):
    index_of = {run: i for i, run in enumerate(data["run_numbers"])}
    rows = [index_of[run] for run in run_numbers]
    return HoodImpactDataset(
        mesh_geometries=[data["mesh_geometries"][i] for i in rows],
        indentor_positions=data["indentor_positions"][rows],
        time_arrays=[data["time_arrays"][i] for i in rows],
        accelerations=[data["accelerations"][i] for i in rows],
        run_numbers=[data["run_numbers"][i] for i in rows],
        preprocessor=preprocessor,
    )


def resolved_config(args, config, bundle, kwargs, data, splits):
    return {
        "format_version": CONFIG_FORMAT_VERSION,
        "architecture": {"name": ARCHITECTURE_NAMES[args.model], "model": args.model, "kwargs": kwargs},
        "data": {
            "data_format": "benchmark", "bundle": str(Path(args.bundle).resolve()), "benchmark": bundle.key,
            "bundle_meta": bundle.meta, "train_on_base_design": bool(args.train_on_base_design),
            "max_runs_per_split": args.max_runs_per_split,
            "mesh": "the design's 2D mesh, z = 0 (every design is the base mesh with nodes moved)",
            "load_point": bundle.meta["load_point"],
            "target": f"{bundle.meta['y_label']} vs {bundle.meta['x_label']} on 101 points",
            "time_input": f"progress = x / {bundle.x_end} in [0, 1]",
            "runs_loaded": len(data["run_numbers"]),
            "splits": {name: {"designs": len(group["design_ids"]), "runs": len(group["run_numbers"])}
                       for name, group in splits.items()},
        },
        "preprocessing": {"prediction_target": "benchmark curve", "mesh_columns": ["X1", "X2", "X3"],
                          "impact_columns": ["X1", "X2"], "scalers_fit_on": "train (mesh: each design once)",
                          "time_subsample_stride": 1, "max_train_time": None},
        "training": {
            **{key: getattr(config, key) for key in ("num_epochs", "batch_size", "learning_rate", "weight_decay", "seed")},
            "device": str(config.device), "optimizer": "AdamW", "loss": "normalized_curve_mse",
            "batch_sampling": "shuffle", "scheduler": "CosineAnnealingLR", "gradient_clip_norm": 1.0,
        },
        "neighbor_graphs": ("Deviator's node encoder: exact nearest neighbours computed on the training device per "
                            "mesh (mesh_neighborhood.device_neighbors)" if args.model == "deviator" else None),
        "wandb": {"mode": args.wandb_mode, "project": args.wandb_project, "entity": args.wandb_entity,
                  "run_name": args.run_name or Path(config.output_dir).name},
        "output_dir": config.output_dir,
    }


def evaluate_splits(model, evaluator, data, preprocessor, splits, bundle, config, directory, train_runs):
    """benchmark_metrics.json and predictions.npz of the current weights; returns the metrics."""
    reference = base_reference(bundle)
    train_designs = splits["train"]["design_ids"]
    groups = {"train": train_runs, **{name: splits[name]["run_numbers"] for name in EVALUATION_SPLITS if name in splits}}
    metrics, saved = {}, {key: [] for key in ("run_number", "stem", "split", "design", "position", "y_true", "y_pred")}
    stem_of = dict(zip(data["run_numbers"], data["source_runs"]))
    for name, runs in groups.items():
        loader = DataLoader(dataset(data, preprocessor, runs), batch_size=config.batch_size, shuffle=False,
                            collate_fn=collate_fn)
        _, predictions, targets = evaluator.evaluate(loader)
        points = len(bundle.progress)
        y_pred, y_true = predictions.reshape(len(runs), points), targets.reshape(len(runs), points)
        designs = [bundle.sample_design(run) for run in runs]
        positions = [bundle.sample_position(run) for run in runs]
        missing = sorted({p for p in positions if p not in reference}, key=str)
        if missing:
            raise ValueError(f"No valid base run at load positions {missing}: the effects have no reference")
        base = np.stack([reference[p] for p in positions])
        nearest = None
        if name != "train":
            pindex = [(int(run) - 1) % bundle.position_count for run in runs]
            nearest = nearest_design_curves(bundle, train_designs, list(zip(designs, pindex)))
        entry = split_scores(y_true, y_pred, base, nearest)
        unseen = np.array([bundle.unseen_position(run) for run in runs])
        if unseen.any() and not unseen.all():
            entry["seen_positions"] = split_scores(y_true[~unseen], y_pred[~unseen], base[~unseen])
            entry["unseen_positions"] = split_scores(y_true[unseen], y_pred[unseen], base[unseen])
        if name == "siblings":
            # One sweep = one sibling set at one load position.
            sibling = [bundle.record(design).get("sibling", {}) for design in designs]
            sets = [f"{s.get('anchor')}@{p}" for s, p in zip(sibling, positions)]
            entry["sibling_sweeps"] = sibling_sweeps(sets, [s.get("member", 0) for s in sibling],
                                                         y_true, y_pred, base)
        metrics[name] = entry
        for key, values in (("run_number", runs), ("stem", [stem_of[r] for r in runs]), ("split", [name] * len(runs)),
                            ("design", designs), ("position", [np.nan if p is None else p for p in positions]),
                            ("y_true", list(y_true)), ("y_pred", list(y_pred))):
            saved[key].extend(values)
    write_json(directory / "benchmark_metrics.json", metrics)
    np.savez_compressed(directory / "predictions.npz", x=bundle.x, **{
        key: np.asarray(values, np.float32 if key.startswith("y_") else None) for key, values in saved.items()})
    return metrics


def log_summary(logger, prefix, metrics):
    for name, entry in metrics.items():
        effect, base = entry["effect"], entry["baselines"]["copy_base"]
        nearest = entry["baselines"].get("nearest_design")
        logger.info("%s%s (%s runs): curve R2 %.4f, rel RMSE %.4f | effect R2 %.3f (copy base %.3f%s) | "
                    "headline effect MAE %.2f pct points, slope %.2f (median |true| %.1f %%)", prefix, name,
                    entry["runs"], entry["curve"]["r2"], entry["curve"]["relative_rmse"], effect["effect_r2"],
                    base["effect_r2"],
                    "" if nearest is None else f", nearest design {nearest['effect_r2']:.3f} vs model "
                    f"{nearest['model_on_same_runs']['effect_r2']:.3f} on its {nearest['runs']} runs",
                    effect["headline_effect_mae_pct_points"], effect["headline_effect_slope"],
                    effect["median_abs_true_headline_effect_pct"])


def main(argv=None):
    args = parse_args(argv)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(args.output_dir or Path("runs") / "benchmark_history" / stamp).resolve()
    if any((output_dir / name).exists() for name in ("config.json", CHECKPOINT_NAME, LAST_CHECKPOINT_NAME)):
        raise FileExistsError(f"Run artifacts already exist in {output_dir}; choose a new --output-dir")
    config = Config(output_dir=str(output_dir), device=torch.device(args.device), seed=args.seed,
                    batch_size=args.batch_size, learning_rate=args.lr, weight_decay=args.weight_decay,
                    num_epochs=args.epochs, time_subsample_stride=1)
    if config.device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; use --device cpu")
    set_seed(config.seed)
    logger = logging.getLogger("benchmark_history.train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.FileHandler(output_dir / "training.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
    run = None
    try:
        kwargs = model_kwargs(args)
        bundle = BenchmarkBundle(args.bundle)
        if kwargs.get("change_locality") and bundle.position_count == 1:
            raise ValueError(f"{bundle.key} has one load case: change locality has no load point to measure from")
        model = build_model(args.model, kwargs)
        title = model_title(args.model, kwargs)
        logger.info("%s: %s", title, kwargs)
        run = initialize_wandb(args, {"bundle": args.bundle, "architecture": {"name": title, "kwargs": kwargs}},
                               output_dir, logger)
        logger.info("%s", bundle)
        data = load_benchmark_data(bundle, include_base=args.train_on_base_design,
                                   max_runs_per_split=args.max_runs_per_split, seed=args.seed)
        splits = benchmark_splits(bundle, data)
        for name, group in splits.items():
            logger.info("  %-11s %6s designs %7s runs", name, len(group["design_ids"]), len(group["run_numbers"]))
        preprocessor = DataPreprocessor(config)
        fit_scalers(preprocessor, bundle, data, splits)
        model.set_coordinate_scalers(preprocessor.mesh_scaler.mean_, preprocessor.mesh_scaler.scale_,
                                     preprocessor.indentor_scaler.mean_, preprocessor.indentor_scaler.scale_)
        model.set_time_scaler(preprocessor.time_scaler.mean_[0], preprocessor.time_scaler.scale_[0])
        designs = sorted({int(d) for d in data["design_ids"]})
        cells = bundle.cells()
        registration = None
        if model.change_path:
            # Step 1 of Deviator's change path: the change-node detector, with the base mesh as the
            # reference. The bundle's tokens are a cache, used only if the same detector found them.
            model.change_detector = change_detector(bundle.base_xyz, bundle.elements)
            changes, registration = register_design_changes(
                model, [bundle.mesh(d) for d in designs], designs, preprocessor.transform_mesh, lambda design: cells,
                cached=design_changes(bundle, designs), workers=args.detect_workers)
            logger.info("Change nodes: %s (detector %s)", registration["tokens"], model.change_detector.signature)
            if model.design_change_features == "edit":
                scale = change_displacement_rms(changes,
                                                [d for d in splits["train"]["design_ids"] if d != BASE_DESIGN_ID])
                model.set_change_displacement_scale(scale)
                registration["edit_displacement_scale_mm"] = scale
                logger.info("Edit tokens: base position + displacement / %.3f mm (RMS over the training designs)",
                            scale)
            counts = [len(changes[d]["static"]) for d in designs if d != BASE_DESIGN_ID]
            logger.info("Edit tokens per design: %s-%s (median %s)", min(counts), max(counts),
                        int(np.median(counts)))
            model.design_changes.save(output_dir / TABLE_FILE)
            model.change_detector.save(output_dir / DETECTOR_FILE)
        else:
            logger.info("No change path: %s reads the mesh and the load point only; no change nodes are detected",
                        title)
        # MeshGraphNet's mesh edges: every design shares the base mesh's elements.
        mesh_graphs = register_mesh_graphs(model, [bundle.mesh(d) for d in designs], designs,
                                           preprocessor.transform_mesh, lambda design: cells)
        if mesh_graphs is not None:
            model.mesh_graphs.save(output_dir / GRAPH_FILE)
        if model.neighborhood_blocks:
            model.neighbor_cache = NeighborGraphCache(capacity=64, device_knn=True)
        saved_config = resolved_config(args, config, bundle, kwargs, data, splits)
        if registration is not None:
            saved_config["design_change"] = {"registration": registration, "file": TABLE_FILE,
                                             "static_channels": ["base_x", "base_y", "base_z", "dx", "dy", "dz"]}
        if mesh_graphs is not None:
            saved_config["mesh_graphs"] = mesh_graphs
        saved_config["parameters"] = {"total": sum(p.numel() for p in model.parameters()),
                                      "node_encoder": model.node_encoder_parameter_count()}
        write_json(output_dir / "config.json", saved_config)
        write_json(output_dir / "splits.json", splits)
        preprocessor.save_scalers(str(output_dir / "scalers.joblib"))
        np.save(output_dir / "prediction_times.npy", bundle.progress, allow_pickle=False)
        run.config.update(saved_config, allow_val_change=True)
        logger.info("Parameters: %s (node encoder %s: %s)", saved_config["parameters"]["total"],
                    model.node_encoder, saved_config["parameters"]["node_encoder"])

        train_loader = DataLoader(dataset(data, preprocessor, splits["train"]["run_numbers"]),
                                  batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn,
                                  num_workers=args.num_workers, pin_memory=config.device.type == "cuda",
                                  persistent_workers=args.num_workers > 0)
        val_loader = DataLoader(dataset(data, preprocessor, splits["validation"]["run_numbers"]),
                                batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn,
                                num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
        trainer = Trainer(model, train_loader, val_loader, config, preprocessor)
        history = trainer.train()
        write_json(output_dir / "training_history.json", history)
        export_training_history_plot(history, output_dir, title)
        if not (output_dir / CHECKPOINT_NAME).exists():
            raise RuntimeError("Training produced no finite best validation checkpoint")

        rng = np.random.default_rng(config.seed)
        train_runs = splits["train"]["run_numbers"]
        if len(train_runs) > args.train_eval_runs:
            train_runs = sorted(rng.choice(train_runs, args.train_eval_runs, replace=False).tolist())
        evaluator = Evaluator(model, config, preprocessor)
        results = {}
        for label, path, directory in (("", output_dir / CHECKPOINT_NAME, output_dir),
                                       ("last_checkpoint/", output_dir / LAST_CHECKPOINT_NAME,
                                        output_dir / "last_checkpoint")):
            directory.mkdir(exist_ok=True)
            checkpoint = torch.load(path, map_location=config.device, weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            metrics = evaluate_splits(model, evaluator, data, preprocessor, splits, bundle, config, directory, train_runs)
            log_summary(logger, label, metrics)
            flat = {f"{label}{name}/{group}/{key}": value for name, entry in metrics.items()
                    for group in ("curve", "effect") for key, value in entry[group].items()}
            run.summary.update(flat)
            results[label or "best"] = metrics
        logger.info("Finished. Run artifacts: %s", output_dir)
        return results
    finally:
        if run is not None:
            run.finish(exit_code=0 if sys.exc_info()[0] is None else 1)
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    main()
