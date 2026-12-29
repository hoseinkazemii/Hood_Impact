"""Train Deviator, or a literature baseline, on one local-edit benchmark (B1 plate, B3 heat sink, B4 beam).

    python data_generation/benchmarks/bundle.py --root $DATA --benchmark B4     # once, after new runs
    python train_benchmark.py --bundle $DATA/training/B4_bundle.npz --device cuda
    python train_benchmark.py --bundle ... --model transolver --model-options '{"n_layers": 4}'

The models, their options and the optimization are the hood's (train_hood.py: same model
options and --model choices); only the data differ (deviator.data.benchmarks): the design's
mesh (2D, z = 0) and load point in, its main curve on 101 points out. Deviator's edit tokens
are the moved boundary nodes; the baselines read no change nodes. The curve's x is given as
progress x / x_end in [0, 1], and the Fourier time features default to 0.5-16 cycles per
curve (the hood's 20-640 Hz over its 25 ms).

Splits come from the campaign plan: train; validation (model selection); test (B3/B4 also at
two load positions no training design is solved at); ood_combo (3 features), ood_extent (sizes
past the training ranges) and siblings (size sweeps) are evaluation sets only. The base
design's true curves are the reference the edit effects are measured from, never an input;
with --train-on-base-design its runs are also training runs.

Budget: an epoch is --train-runs-per-epoch runs (default 1,260, the hood's training runs per
epoch), read from a seeded stream of shuffles of the training runs, so every problem gets the
hood's optimizer steps and cosine schedule and still sees every training run (B1 about 15
times, B3 3.4, B4 4.8 in 100 epochs). Each epoch's validation loss (model selection) is
taken on --val-runs fixed validation runs (default 512), the same for every seed and trial;
the final scores use every run of every split. --train-runs-per-epoch 0 --val-runs 0 trains
full passes on the whole validation split.

Outputs (--output-dir, default runs/benchmarks/<timestamp>): config.json, splits.json,
validation_subset.json, scalers.joblib, prediction_times.npy, best_model.pt, last_model.pt,
training_history.json,
design_change_nodes.npz and design_change_detector.npz (Deviator), mesh_graph_edges.npz
(MeshGraphNet), and per checkpoint (best here, last in last_checkpoint/):
benchmark_metrics.json (deviator.metrics.benchmarks) and predictions.npz (every evaluated
run's true and predicted curve).

--resume-from continues a stopped run into a new --output-dir with the saved settings, scalers
and split (a run stopped after its last epoch only evaluates); sweep.py does it by itself.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from deviator.data.benchmarks import (
    BASE_DESIGN_ID, EVALUATION_SPLITS, BenchmarkBundle, base_reference, benchmark_splits, change_detector,
    design_changes, load_benchmark_data, model_mesh,
)
from deviator.data.dataset import SCALERS_FILE, EpochSampler, Scalers, make_loader, subset, validate_data
from deviator.inference import TIMES_FILE
from deviator.metrics.benchmarks import headline, nearest_design_curves, sibling_sweeps, split_scores
from deviator.metrics.scores import base_design_fit, log_values, summary_line
from deviator.models import (
    CONFIG_VERSION, MODEL_DEFAULTS, add_model_arguments, apply_model_arguments, architecture_config, build_model,
    model_arguments, model_kwargs, model_title, saved_model,
)
from deviator.models.change_detection import DETECTOR_FILE, STATIC_CHANNELS, DesignChangeDetector
from deviator.models.deviator import TABLE_FILE, DesignChangeTable, change_displacement_rms, register_design_changes
from deviator.models.meshgraphnet import GRAPH_FILE, register_mesh_graphs
from deviator.models.neighborhood import NeighborGraphCache
from deviator.training import (
    BEST_CHECKPOINT, LAST_CHECKPOINT, Evaluator, Trainer, TrainingConfig, resume_checkpoint, set_seed,
    start_resumed_run,
)
from deviator.utils import (
    add_wandb_arguments, check_wandb_mode, explicit_options, initialize_wandb, parse_bool, read_json, start_logging,
    stop_logging, write_json,
)

# The hood's options, with the time band in cycles per curve (progress 0-1 is the "time").
BENCHMARK_MODEL_DEFAULTS = {**MODEL_DEFAULTS, "fourier_min_frequency_hz": 0.5, "fourier_max_frequency_hz": 16.0}
TRAIN_EVAL_RUNS = 2048
# The equal-samples budget: the hood's training runs per epoch (70 edited designs x 18 impact
# locations), and a fixed validation subset (a multiple of the batch size: equal batch weights).
TRAIN_RUNS_PER_EPOCH = 1260
VALIDATION_RUNS = 512
VALIDATION_SUBSET_SEED = 0  # not --seed: every trial and seed selects on the same runs
VALIDATION_SUBSET_FILE = "validation_subset.json"
# Bundle meta entries that may differ between two builds of the same runs.
BUILD_ONLY_META = ("created", "root")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = parser.add_argument_group("data")
    data.add_argument("--bundle", help="<root>/training/<B>_bundle.npz (on --resume-from: the saved one)")
    data.add_argument("--train-on-base-design", type=parse_bool, default=False, metavar="{true,false}")
    data.add_argument("--max-runs-per-split", type=int,
                      help="Keep a fixed random subset of each split's runs (quick runs and tests).")
    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--weight-decay", type=float, default=1e-5)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--device", help="cpu, cuda or cuda:N (default: cuda if available).")
    training.add_argument("--output-dir", help="New run directory (default runs/benchmarks/<timestamp>).")
    training.add_argument("--train-runs-per-epoch", type=int, default=TRAIN_RUNS_PER_EPOCH,
                          help="Training runs per epoch, from a seeded stream of shuffles (default: the hood's "
                               "1,260); 0 = one full pass per epoch.")
    training.add_argument("--val-runs", type=int, default=VALIDATION_RUNS,
                          help="Validation runs scored each epoch for model selection: a fixed random subset, the "
                               "same for every seed (0 = all). The final scores use every run.")
    training.add_argument("--train-eval-runs", type=int, default=TRAIN_EVAL_RUNS,
                          help="Training runs scored after training (a fixed random subset).")
    training.add_argument("--resume-from", help="A run directory (latest, else best checkpoint) or checkpoint "
                                                "file; the continued run goes to a new --output-dir.")
    training.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    training.add_argument("--detect-workers", type=int, default=8,
                          help="Processes for Deviator's change-node detector when the bundle's cached tokens "
                               "cannot be used.")
    add_model_arguments(parser.add_argument_group("model"), BENCHMARK_MODEL_DEFAULTS)
    add_wandb_arguments(parser)
    args = parser.parse_args(argv)
    argv = sys.argv[1:] if argv is None else argv
    check_wandb_mode(parser, args)
    apply_model_arguments(args, parser, argv)
    if args.resume_from:
        restore_resume_arguments(args, parser, argv)
    elif not args.bundle:
        parser.error("--bundle is required (unless --resume-from)")
    for option in ("train_runs_per_epoch", "val_runs", "train_eval_runs"):
        if getattr(args, option) < 0:
            parser.error(f"--{option.replace('_', '-')} must be 0 or more")
    return args


def restore_resume_arguments(args, parser, argv):
    """Take the saved run's settings; only the bundle may be relocated (it must hold the same runs)."""
    source = resume_checkpoint(args.resume_from)
    source_dir = source.parent
    if not (source_dir / "config.json").is_file():
        parser.error(f"Missing resume artifact: {source_dir / 'config.json'}")
    saved = read_json(source_dir / "config.json")
    try:
        model, kwargs = saved_model(saved)
    except ValueError as error:
        parser.error(f"Cannot resume {source_dir}: {error}")
    if saved["data"].get("dataset") != "benchmark":
        parser.error("Resume requires a run of train_benchmark.py")
    tables = (TABLE_FILE, DETECTOR_FILE) if "design_change" in saved else ()
    for path in (source, *(source_dir / name for name in ("splits.json", VALIDATION_SUBSET_FILE, SCALERS_FILE,
                                                          TIMES_FILE, *tables))):
        if not path.is_file():
            parser.error(f"Missing resume artifact: {path}")
    training, data = saved["training"], saved["data"]
    settings = {**BENCHMARK_MODEL_DEFAULTS, **model_arguments(model, kwargs),
                "epochs": training["num_epochs"], "batch_size": training["batch_size"], "lr": training["learning_rate"],
                "weight_decay": training["weight_decay"], "seed": training["seed"],
                "train_runs_per_epoch": training["train_runs_per_epoch"], "val_runs": training["val_runs"],
                "train_eval_runs": training["train_eval_runs"], "train_on_base_design": data["train_on_base_design"],
                "max_runs_per_split": data["max_runs_per_split"]}
    explicit = explicit_options(argv)
    for key, value in settings.items():
        option = "--" + key.replace("_", "-")
        if option in explicit and getattr(args, key) != value:
            parser.error(f"Resume must retain the saved {option}={value!r}; omit the conflicting option")
        setattr(args, key, value)
    args.bundle = args.bundle or data["bundle"]
    args.resume_from, args.resume_config = str(source), saved
    args.resume_splits = read_json(source_dir / "splits.json")
    args.resume_validation = read_json(source_dir / VALIDATION_SUBSET_FILE)


def validation_subset(samples, runs):
    """The validation runs scored each epoch: ``runs`` of them (0 = all), the same for every seed."""
    samples = sorted(samples)
    if not runs or runs >= len(samples):
        return samples
    rng = np.random.default_rng(VALIDATION_SUBSET_SEED)
    return sorted(rng.choice(samples, runs, replace=False).tolist())


def batch_sampling(args, train_runs):
    """config.json's description of how each epoch's training runs are drawn."""
    if not args.train_runs_per_epoch:
        return f"shuffle: one full pass over the {train_runs} training runs per epoch"
    passes = args.train_runs_per_epoch * args.epochs / train_runs
    return (f"EpochSampler: {args.train_runs_per_epoch} runs per epoch from seeded shuffles of the {train_runs} "
            f"training runs ({passes:.2f} passes in {args.epochs} epochs)")


def check_same_bundle(bundle, saved):
    """A resumed run's bundle (possibly moved or rebuilt) must hold the source run's campaign."""
    mine, theirs = ({key: value for key, value in meta.items() if key not in BUILD_ONLY_META}
                    for meta in (bundle.meta, saved["data"]["bundle_meta"]))
    if mine != theirs:
        changed = sorted(key for key in set(mine) | set(theirs) if mine.get(key) != theirs.get(key))
        raise ValueError(f"The bundle differs from the resumed run's ({changed})")


def fit_scalers(bundle, data, splits):
    """Train-only scalers. The mesh scaler sees each training design once (not once per run)."""
    scalers = Scalers()
    index_of = {sample: i for i, sample in enumerate(data["samples"])}
    rows = [index_of[sample] for sample in splits["train"]["samples"]]
    for design in sorted({int(data["designs"][i]) for i in rows}):
        scalers.mesh.partial_fit(bundle.mesh(design))
    scalers.load.fit(data["loads"][rows])
    scalers.time.fit(bundle.progress.reshape(-1, 1))
    scalers.response.fit(np.concatenate([data["responses"][i] for i in rows]).reshape(-1, 1))
    return scalers


def run_config(args, config, bundle, kwargs, data, splits, validation):
    return {
        "format_version": CONFIG_VERSION,
        "architecture": architecture_config(args.model, kwargs),
        "data": {
            "dataset": "benchmark", "bundle": str(Path(args.bundle).resolve()), "benchmark": bundle.key,
            "bundle_meta": bundle.meta, "train_on_base_design": bool(args.train_on_base_design),
            "max_runs_per_split": args.max_runs_per_split,
            "mesh": "the design's 2D mesh, z = 0 (every design is the base mesh with nodes moved)",
            "load_point": bundle.meta["load_point"],
            "target": f"{bundle.meta['y_label']} vs {bundle.meta['x_label']} on 101 points",
            "time_input": f"progress = x / {bundle.x_end} in [0, 1]",
            "scalers_fit_on": "train (mesh: each design once)",
            "runs_loaded": len(data["samples"]),
            "splits": {name: {"designs": len(group["design_ids"]), "runs": len(group["samples"])}
                       for name, group in splits.items()},
        },
        "training": {**config.describe(), "batch_sampling": batch_sampling(args, len(splits["train"]["samples"])),
                     "train_runs_per_epoch": args.train_runs_per_epoch, "val_runs": args.val_runs,
                     "validation_runs_scored_per_epoch": len(validation),
                     "validation_subset": f"{VALIDATION_SUBSET_FILE} (seed {VALIDATION_SUBSET_SEED}, every seed)",
                     "train_eval_runs": args.train_eval_runs, "resume_from": args.resume_from},
        "neighbor_graphs": ("exact nearest neighbours computed on the training device per mesh"
                            if args.model == "deviator" else None),
        "wandb": {"mode": args.wandb_mode, "project": args.wandb_project, "entity": args.wandb_entity,
                  "run_name": args.run_name or Path(config.output_dir).name},
        "output_dir": config.output_dir,
    }


def evaluate_splits(evaluator, data, scalers, splits, bundle, batch_size, directory, train_samples):
    """benchmark_metrics.json and predictions.npz of the current weights; returns the metrics."""
    reference = base_reference(bundle)
    train_designs = splits["train"]["design_ids"]
    groups = {"train": train_samples,
              **{name: splits[name]["samples"] for name in EVALUATION_SPLITS if name in splits}}
    metrics, saved = {}, {key: [] for key in ("sample", "source_run", "split", "design", "position", "y_true",
                                              "y_pred")}
    source_of = dict(zip(data["samples"], data["source_runs"]))
    for name, samples in groups.items():
        _, predictions, targets = evaluator.evaluate(make_loader(subset(data, samples, scalers), batch_size))
        points = len(bundle.progress)
        y_pred, y_true = predictions.reshape(len(samples), points), targets.reshape(len(samples), points)
        designs = [bundle.sample_design(s) for s in samples]
        positions = [bundle.sample_position(s) for s in samples]
        missing = sorted({p for p in positions if p not in reference}, key=str)
        if missing:
            raise ValueError(f"No valid base run at load positions {missing}: the effects have no reference")
        base = np.stack([reference[p] for p in positions])
        # The base design's own runs (training runs with --train-on-base-design) are no edits: as
        # for the hood, they are left out of the edit scores and reported on their own.
        is_base = np.array(designs) == BASE_DESIGN_ID
        edit = ~is_base
        nearest = None
        if name != "train":
            position_index = [(int(s) - 1) % bundle.position_count for s in samples]
            nearest = nearest_design_curves(bundle, train_designs, list(zip(designs, position_index)))[edit]
        entry = split_scores(y_true[edit], y_pred[edit], base[edit], nearest)
        if is_base.any():
            entry["base_design_fit"] = base_design_fit(y_true[is_base], y_pred[is_base], headline)
        unseen = np.array([bundle.unseen_position(s) for s in samples])[edit]
        if unseen.any() and not unseen.all():
            for key, rows in (("seen_positions", ~unseen), ("unseen_positions", unseen)):
                entry[key] = split_scores(y_true[edit][rows], y_pred[edit][rows], base[edit][rows])
        if name == "siblings":
            # One sweep = one sibling set at one load position.
            sibling = [bundle.record(design).get("sibling", {}) for design in designs]
            sets = [f"{s.get('anchor')}@{p}" for s, p in zip(sibling, positions)]
            entry["sibling_sweeps"] = sibling_sweeps(sets, [s.get("member", 0) for s in sibling], y_true, y_pred,
                                                     base)
        metrics[name] = entry
        for key, values in (("sample", samples), ("source_run", [source_of[s] for s in samples]),
                            ("split", [name] * len(samples)), ("design", designs),
                            ("position", [np.nan if p is None else p for p in positions]),
                            ("y_true", list(y_true)), ("y_pred", list(y_pred))):
            saved[key].extend(values)
    write_json(directory / "benchmark_metrics.json", metrics)
    np.savez_compressed(directory / "predictions.npz", x=bundle.x, **{
        key: np.asarray(values, np.float32 if key.startswith("y_") else None) for key, values in saved.items()})
    return metrics


def log_summary(logger, prefix, metrics):
    for name, entry in metrics.items():
        logger.info("%s%s", prefix, summary_line(name, entry, "nearest_design", "headline"))


def main(argv=None):
    args = parse_args(argv)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(args.output_dir or Path("runs") / "benchmarks" / stamp).resolve()
    if any((output_dir / name).exists() for name in ("config.json", BEST_CHECKPOINT, LAST_CHECKPOINT)):
        raise FileExistsError(f"Run artifacts already exist in {output_dir}; choose a new --output-dir")
    config = TrainingConfig(output_dir=str(output_dir), seed=args.seed, batch_size=args.batch_size,
                            learning_rate=args.lr, weight_decay=args.weight_decay, num_epochs=args.epochs,
                            **({"device": args.device} if args.device else {}))
    source_dir = completed = None
    if args.resume_from:
        source_dir = Path(args.resume_from).parent
        completed = start_resumed_run(args.resume_from, config.num_epochs, output_dir)
    set_seed(config.seed)
    logger = start_logging("train_benchmark", output_dir)
    run = None
    try:
        kwargs = model_kwargs(args)
        bundle = BenchmarkBundle(args.bundle)
        model = build_model(args.model, kwargs)
        title = model_title(args.model, kwargs)
        logger.info("%s: %s", title, kwargs)
        if source_dir is not None:
            check_same_bundle(bundle, args.resume_config)
            logger.info("Resume: %s | completed epochs %s | next epoch %s/%s", args.resume_from, completed,
                        min(completed + 1, config.num_epochs), config.num_epochs)
        run = initialize_wandb(args, {"bundle": args.bundle, "architecture": architecture_config(args.model, kwargs)},
                               output_dir, logger)
        logger.info("%s", bundle)
        data = load_benchmark_data(bundle, include_base=args.train_on_base_design,
                                   max_runs_per_split=args.max_runs_per_split, seed=args.seed)
        validate_data(data)
        splits = benchmark_splits(bundle, data)
        for name, group in splits.items():
            logger.info("  %-11s %6s designs %7s runs", name, len(group["design_ids"]), len(group["samples"]))
        validation = validation_subset(splits["validation"]["samples"], args.val_runs)
        if source_dir is not None:
            if splits != args.resume_splits:
                raise ValueError("The loaded runs differ from the resumed run's split")
            if validation != args.resume_validation["samples"]:
                raise ValueError("The validation subset differs from the resumed run's")
            if not np.array_equal(bundle.progress, np.load(source_dir / TIMES_FILE)):
                raise ValueError("The prediction time grid differs from the resumed run's")
        logger.info("Budget: %s | validation loss on %s of %s runs",
                    batch_sampling(args, len(splits["train"]["samples"])), len(validation),
                    len(splits["validation"]["samples"]))
        scalers = (Scalers.load_from(source_dir / SCALERS_FILE) if source_dir is not None
                   else fit_scalers(bundle, data, splits))
        model.set_scalers(scalers.mesh.mean_, scalers.mesh.scale_, scalers.time.mean_[0], scalers.time.scale_[0])
        designs = sorted(set(data["designs"]))
        cells = bundle.cells()
        saved_config = run_config(args, config, bundle, kwargs, data, splits, validation)
        if source_dir is not None:
            saved_config["training"]["resumed_after_epoch"] = completed
        if model.change_path:
            # Step 1 of Deviator's change path: the change-node detector, with the base mesh as the
            # reference. The bundle's tokens are a cache, used only if the same detector found them.
            model.change_detector = change_detector(bundle.base_xyz, bundle.elements)
            changes, registration = register_design_changes(
                model, [bundle.mesh(d) for d in designs], designs, scalers.transform_mesh, lambda design: cells,
                cached=design_changes(bundle, designs), workers=args.detect_workers)
            logger.info("Change nodes: %s (detector %s)", registration["tokens"], model.change_detector.signature)
            if source_dir is not None:
                if not model.design_changes.same_as(DesignChangeTable.load(source_dir / TABLE_FILE)):
                    raise ValueError("The design-change table differs from the resumed run's")
                if DesignChangeDetector.load(source_dir / DETECTOR_FILE).signature != model.change_detector.signature:
                    raise ValueError("The change-node detector differs from the resumed run's")
            scale = change_displacement_rms(changes, [d for d in splits["train"]["design_ids"] if d != BASE_DESIGN_ID])
            model.set_change_displacement_scale(scale)
            registration["edit_displacement_scale_mm"] = scale
            counts = [len(changes[d]["static"]) for d in designs if d != BASE_DESIGN_ID]
            logger.info("Edit tokens: anchor + offset / %.3f mm (RMS over the training designs) | %s-%s per design "
                        "(median %s)", scale, min(counts), max(counts), int(np.median(counts)))
            model.design_changes.save(output_dir / TABLE_FILE)
            model.change_detector.save(output_dir / DETECTOR_FILE)
            saved_config["design_change"] = {"registration": registration, "file": TABLE_FILE,
                                             "detector_file": DETECTOR_FILE,
                                             "static_channels": list(STATIC_CHANNELS)}
        elif args.base_geometry:
            saved_config["base_geometry"] = scalers.fit_displacement(
                model_mesh(bundle.base_xyz), (bundle.mesh(d) for d in splits["train"]["design_ids"]))
            logger.info("Base geometry: %s reads the mesh, each node's displacement from the base design / %.3f mm "
                        "and the load point", title, scalers.displacement_scale)
        else:
            logger.info("No change path: %s reads the mesh and the load point only", title)
        # MeshGraphNet's mesh edges: every design shares the base mesh's elements.
        mesh_graphs = register_mesh_graphs(model, [bundle.mesh(d) for d in designs], designs,
                                           scalers.transform_mesh, lambda design: cells)
        if mesh_graphs is not None:
            model.mesh_graphs.save(output_dir / GRAPH_FILE)
            saved_config["mesh_graphs"] = mesh_graphs
        if model.neighborhood_blocks:
            model.neighbor_cache = NeighborGraphCache(capacity=64, device_knn=True)
        saved_config["parameters"] = {"total": sum(p.numel() for p in model.parameters()),
                                      "node_encoder": model.node_encoder_parameter_count()}
        write_json(output_dir / "config.json", saved_config)
        write_json(output_dir / "splits.json", splits)
        write_json(output_dir / VALIDATION_SUBSET_FILE, {
            "seed": VALIDATION_SUBSET_SEED, "runs": len(validation), "of": len(splits["validation"]["samples"]),
            "samples": validation})
        scalers.save(output_dir / SCALERS_FILE)
        np.save(output_dir / TIMES_FILE, bundle.progress, allow_pickle=False)
        run.config.update(saved_config, allow_val_change=True)
        logger.info("Parameters: %s (node encoder %s: %s)", saved_config["parameters"]["total"],
                    model.node_encoder, saved_config["parameters"]["node_encoder"])

        train_set = subset(data, splits["train"]["samples"], scalers)
        sampler = EpochSampler(len(train_set), args.train_runs_per_epoch, config.seed) if args.train_runs_per_epoch \
            else None
        train_loader = make_loader(train_set, config.batch_size, shuffle=sampler is None, device=config.device,
                                   num_workers=args.num_workers, sampler=sampler)
        val_loader = make_loader(subset(data, validation, scalers), config.batch_size, num_workers=args.num_workers)
        trainer = Trainer(model, train_loader, val_loader, config, scalers, log=run.log)
        if source_dir is not None:
            trainer.load_checkpoint(args.resume_from)
            run.summary["resumed_after_epoch"] = completed
        history = trainer.train()
        write_json(output_dir / "training_history.json", history)
        run.summary.update({"best_val_loss": history["best_val_loss"], "best_epoch": history["best_epoch"]})
        if not (output_dir / BEST_CHECKPOINT).exists():
            raise RuntimeError("Training produced no finite validation loss; inspect the losses and the data")

        rng = np.random.default_rng(config.seed)
        train_samples = splits["train"]["samples"]
        if len(train_samples) > args.train_eval_runs:
            train_samples = sorted(rng.choice(train_samples, args.train_eval_runs, replace=False).tolist())
        evaluator = Evaluator(model, config, scalers)
        results = {}
        for label, checkpoint, directory in (("", BEST_CHECKPOINT, output_dir),
                                             ("last_checkpoint/", LAST_CHECKPOINT, output_dir / "last_checkpoint")):
            directory.mkdir(exist_ok=True)
            state = torch.load(output_dir / checkpoint, map_location=config.device, weights_only=True)
            model.load_state_dict(state["model_state_dict"], strict=True)
            metrics = evaluate_splits(evaluator, data, scalers, splits, bundle, config.batch_size, directory,
                                      train_samples)
            log_summary(logger, label, metrics)
            run.summary.update(log_values(metrics, prefix=label))
            results["last" if label else "best"] = metrics
        logger.info("Finished. Run artifacts: %s", output_dir)
        return results
    finally:
        if run is not None:
            run.finish(exit_code=0 if sys.exc_info()[0] is None else 1)
        stop_logging(logger)


if __name__ == "__main__":
    main()
