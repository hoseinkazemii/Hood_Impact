"""Train Deviator, or a literature baseline, on the hood local-edit dataset.

    python train_hood.py --device cuda                                     # Deviator
    python train_hood.py --model transolver --model-options '{"n_layers": 4}'
    python train_hood.py --change-path false                               # the ablation
    python train_hood.py --preflight --device cuda                         # check data and GPU, train nothing

Inputs are the hood geometry (design 6's inner panel with each design's edit) and the impact
location; the target is the headform acceleration. No simulated response is ever an input.
Designs are held out whole: --test-designs (N54) and --val-designs (N55). Design 6, the
unedited base hood, is the reference the edit effects are measured from; with
--train-on-base-design true its runs are also training samples (never held out).

``--model deviator`` (default) is this work: its node encoder and its change path. A baseline
(``--model transolver|geotransolver|meshgraphnet``) is the same network with the baseline's node
encoder, no change path and the same load conditioning; its options go in ``--model-options``
(JSON, PhysicsNeMo's names), and Deviator's own options are refused for it. ``--base-geometry
true`` (a baseline only, the side experiment of sweep.py base-geometry) also gives it each
node's displacement from the base design.

Outputs (--output-dir, default runs/hood/<timestamp>): config.json, splits.json,
scalers.joblib, prediction_times.npy, best_model.pt, last_model.pt, training_history.json,
local_edit_samples.csv, design_change_nodes.npz/.json and design_change_detector.npz
(Deviator), mesh_graph_edges.npz (MeshGraphNet), and per checkpoint (best here, last in
last_checkpoint/): metrics.json, {train,validation,test}_acceleration_histories.csv,
local_edit_metrics.json and local_edit_runs.csv (deviator.metrics.hood).
--resume-from continues a run into a new --output-dir. scripts/train_hood.sbatch is the
launcher on NCSA Delta.
"""
import argparse
import platform
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deviator.data.dataset import SCALERS_FILE, Scalers, make_loader, subset, validate_data
from deviator.data.hood import (
    BASE_DESIGN, BASE_DESIGN_ID, DEFAULT_TEST_DESIGNS, DEFAULT_VAL_DESIGNS, EDITED_LOCATIONS, LOCATIONS, HoodData,
    HoodGeometry, base_reference_curves, dataset_rows, design_classes, design_name, hood_splits, load_hood_data,
    sample_location, sample_number,
)
from deviator.inference import TIMES_FILE
from deviator.metrics.hood import local_edit_report, write_local_edit_report
from deviator.metrics.scores import log_values, summary_line
from deviator.models import (
    CONFIG_VERSION, MODEL_DEFAULTS, add_model_arguments, apply_model_arguments, architecture_config, build_model,
    model_arguments, model_kwargs, model_title, saved_model,
)
from deviator.models.change_detection import DETECTOR_FILE, STATIC_CHANNELS, DesignChangeDetector, change_summary
from deviator.models.deviator import TABLE_FILE, DesignChangeTable, change_displacement_rms, register_design_changes
from deviator.models.meshgraphnet import GRAPH_FILE, register_mesh_graphs
from deviator.models.neighborhood import prepare_model_neighbor_graphs
from deviator.training import (
    BEST_CHECKPOINT, LAST_CHECKPOINT, Evaluator, Trainer, TrainingConfig, resume_checkpoint, set_seed,
    start_resumed_run,
)
from deviator.utils import (
    add_wandb_arguments, check_wandb_mode, explicit_options, initialize_wandb, parse_bool, read_json, start_logging,
    stop_logging, write_json,
)

TRAINING_DEFAULTS = {"epochs": 100, "batch_size": 8, "lr": 3e-4, "weight_decay": 1e-5, "seed": 42,
                     "time_subsample_stride": 16}
SPLITS = ("train", "validation", "test")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = parser.add_argument_group("data")
    data.add_argument("--inp-dir", help="Folder with a design-6 deck (default Data/HoodImpact_LocalEdits/inp_files).")
    data.add_argument("--manifest", help="The run manifest (default .../manifest_local_edits.csv).")
    data.add_argument("--acceleration-dir", help="The curves (default .../output_history_acc).")
    data.add_argument("--test-designs", type=int, nargs="+", default=list(DEFAULT_TEST_DESIGNS),
                      help="Edited design numbers: 54 is N54.")
    data.add_argument("--val-designs", type=int, nargs="+", default=list(DEFAULT_VAL_DESIGNS))
    data.add_argument("--max-train-time", type=float, help="Cut the curves at this time (s) before subsampling.")
    data.add_argument("--time-subsample-stride", type=int, help="Keep every Nth curve point (16: 63 of 1000).")
    data.add_argument("--train-on-base-design", type=parse_bool, default=False, metavar="{true,false}",
                      help="Also train on design 6 (its 142 runs, no change nodes); it is never held out.")
    training = parser.add_argument_group("training")
    for key in ("epochs", "batch_size", "lr", "weight_decay", "seed"):
        training.add_argument(f"--{key.replace('_', '-')}", type=type(TRAINING_DEFAULTS[key]),
                              help=f"default {TRAINING_DEFAULTS[key]}")
    training.add_argument("--device", help="cpu, cuda or cuda:N (default: cuda if available).")
    training.add_argument("--output-dir", help="New run directory (default runs/hood/<timestamp>).")
    training.add_argument("--neighbor-cache-dir", help="Persistent kNN graphs of Deviator's node encoder "
                                                       "(default neighbor_graphs beside inp_files).")
    training.add_argument("--resume-from", help="A run directory (latest, else best checkpoint) or checkpoint "
                                                "file; the continued run goes to a new --output-dir.")
    training.add_argument("--preflight", action="store_true",
                          help="Check the data, the split and (with --device cuda) one forward/backward of "
                               "the configured model, then exit without training.")
    add_model_arguments(parser.add_argument_group("model"), MODEL_DEFAULTS)
    add_wandb_arguments(parser)
    args = parser.parse_args(argv)
    argv = sys.argv[1:] if argv is None else argv
    check_wandb_mode(parser, args)
    apply_model_arguments(args, parser, argv)
    if args.resume_from:
        restore_resume_arguments(args, parser, argv)
    for key, value in TRAINING_DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def restore_resume_arguments(args, parser, argv):
    """Take the saved run's settings; only the data paths may be relocated."""
    source = resume_checkpoint(args.resume_from)
    source_dir = source.parent
    if not (source_dir / "config.json").is_file():
        parser.error(f"Missing resume artifact: {source_dir / 'config.json'}")
    saved = read_json(source_dir / "config.json")
    try:
        model, kwargs = saved_model(saved)
    except ValueError as error:
        parser.error(f"Cannot resume {source_dir}: {error}")
    if saved["data"].get("dataset") != "hood":
        parser.error("Resume requires a run of train_hood.py")
    tables = (TABLE_FILE, DETECTOR_FILE) if model == "deviator" and kwargs.get("change_path", True) else ()
    for path in (source, *(source_dir / name for name in ("splits.json", SCALERS_FILE, TIMES_FILE, *tables))):
        if not path.is_file():
            parser.error(f"Missing resume artifact: {path}")
    splits = read_json(source_dir / "splits.json")
    training, data = saved["training"], saved["data"]
    settings = {**MODEL_DEFAULTS, **model_arguments(model, kwargs),
                "epochs": training["num_epochs"], "batch_size": training["batch_size"], "lr": training["learning_rate"],
                "weight_decay": training["weight_decay"], "seed": training["seed"],
                "max_train_time": data["max_train_time"], "time_subsample_stride": data["time_subsample_stride"],
                "train_on_base_design": data["train_on_base_design"],
                "test_designs": splits["test"]["design_ids"], "val_designs": splits["validation"]["design_ids"]}
    explicit = explicit_options(argv)
    for key, value in settings.items():
        option = "--" + key.replace("_", "-")
        if option in explicit and getattr(args, key) != value:
            parser.error(f"Resume must retain the saved {option}={value!r}; omit the conflicting option")
        setattr(args, key, value)
    for key, saved_key in (("inp_dir", "inp_dir"), ("manifest", "manifest_path"), ("acceleration_dir", "acceleration_dir")):
        if getattr(args, key) is None:
            setattr(args, key, data[saved_key])
    args.resume_from, args.resume_config, args.resume_splits = str(source), saved, splits


def hood_data(args) -> HoodData:
    defaults = HoodData()
    return HoodData(inp_dir=args.inp_dir or defaults.inp_dir, manifest_path=args.manifest or defaults.manifest_path,
                    acceleration_dir=args.acceleration_dir or defaults.acceleration_dir,
                    max_train_time=args.max_train_time, time_subsample_stride=args.time_subsample_stride)


def neighbor_cache_directory(args, hood):
    return Path(args.neighbor_cache_dir or Path(hood.inp_dir).parent / "neighbor_graphs")


def check_resume_checkpoint(args, config, output_dir):
    """The resume checkpoint's epoch count and schedule; seeds the new run with the source's checkpoints."""
    return Path(args.resume_from).parent, start_resumed_run(args.resume_from, config.num_epochs, output_dir)


def run_config(args, hood, config, kwargs):
    change_path = args.model == "deviator" and args.change_path
    data = {**hood.describe(), "train_on_base_design": bool(args.train_on_base_design),
            "excluded_impact_roles": ["far"],
            "sample_number": "142 * n + location for design Nn (design 6 = design 0)",
            "mesh": "inner panel of one design-6 deck plus dz from design_changes/<design>_changed_nodes.csv",
            "base_design": ("D6 is also a training design (its runs have no change nodes); it is never held out, and "
                            "the edit effects are measured against its true curves" if args.train_on_base_design else
                            "D6 is not trained on; its true curves are read after training, as the reference the "
                            "edit effects are measured from (never a network input)"),
            "change_nodes": ("found by Deviator's change-node detector: each design's inner panel against design "
                             "6's, without node IDs" if change_path else "none: only Deviator's change path reads them")}
    return {"format_version": CONFIG_VERSION, "architecture": architecture_config(args.model, kwargs), "data": data,
            "training": {**config.describe(), "resume_from": args.resume_from},
            "wandb": {"mode": args.wandb_mode, "project": args.wandb_project, "entity": args.wandb_entity,
                      "run_name": args.run_name or Path(config.output_dir).name},
            "output_dir": config.output_dir}


def register_change_nodes(model, data, splits, scalers, geometry, base_deck, source_dir, output_dir, logger):
    """Step 1 of Deviator's change path for every loaded design; saves the table and the detector."""
    changes, registration = register_design_changes(model, data["meshes"], data["designs"], scalers.transform_mesh,
                                                    geometry.cells)
    untokened = [design_name(d) for d in registration["designs_without_tokens"] if d != BASE_DESIGN_ID]
    if untokened:
        raise ValueError(f"The change-node detector finds no change in {untokened} against design 6")
    counts = [len(change["static"]) for design, change in changes.items() if design != BASE_DESIGN_ID]
    logger.info("Change nodes: %s edited designs, %s-%s tokens each (median %s)", len(counts), min(counts),
                max(counts), int(np.median(counts)))
    if source_dir is not None:
        if not model.design_changes.same_as(DesignChangeTable.load(source_dir / TABLE_FILE)):
            raise ValueError("The design-change table differs from the resumed run's; the decks or scalers changed")
        if DesignChangeDetector.load(source_dir / DETECTOR_FILE).signature != model.change_detector.signature:
            raise ValueError("The change-node detector differs from the resumed run's")
    scale = change_displacement_rms(changes, splits["train"]["design_ids"])
    model.set_change_displacement_scale(scale)
    registration["edit_displacement_scale_mm"] = scale
    logger.info("Edit tokens: anchor + offset / %.3f mm (RMS offset of the training designs' tokens)", scale)
    model.design_changes.save(output_dir / TABLE_FILE)
    model.change_detector.save(output_dir / DETECTOR_FILE)
    write_json(output_dir / "design_change_nodes.json", {
        "rule": "each design's inner panel against design 6's (DesignChangeDetector, no node IDs); every changed "
                "node of either design is a token: its anchor on design 6 and its offset to the design (mm)",
        "static_channels": list(STATIC_CHANNELS), "base_deck": str(base_deck), "registration": registration,
        "designs": change_summary(changes, design_name)})
    return {"file": TABLE_FILE, "detector_file": DETECTOR_FILE, "static_channels": list(STATIC_CHANNELS),
            "registration": registration}


def prediction_grid(model, data, logger):
    times = np.asarray(data["times"][0], dtype=np.float32)
    if not all(np.array_equal(times, other) for other in data["times"]):
        raise ValueError("The loaded curves do not share one time grid")
    nyquist = 0.5 / float(np.diff(times).max()) if len(times) > 1 else None
    frequencies = model.time_frequencies_hz.tolist()
    logger.info("Fourier time features: %s Hz | sampled Nyquist %s Hz", np.round(frequencies, 1).tolist(), nyquist)
    if nyquist is not None and frequencies[-1] >= nyquist:
        logger.warning("The highest Fourier frequency (%s Hz) reaches the sampled Nyquist frequency (%s Hz); "
                       "use a lower --fourier-max-frequency-hz", frequencies[-1], nyquist)
    return times, {"file": TIMES_FILE, "time_points": len(times), "time_units": "s",
                   "fourier_frequencies_hz": frequencies, "sampled_nyquist_hz": nyquist}


def export_histories(path, dataset, predictions, targets):
    """Every run's true and predicted curve, flattened in the dataset's order."""
    counts = [len(times) for times in dataset.times]
    if sum(counts) != len(predictions) or len(targets) != len(predictions):
        raise ValueError("Predictions do not match the sampled histories")
    pd.DataFrame({"sample": np.repeat(dataset.samples, counts), "time": np.concatenate(dataset.times),
                  "acceleration_true_g": targets, "acceleration_pred_g": predictions}).to_csv(path, index=False)


def main(argv=None):
    args = parse_args(argv)
    if args.preflight:
        return preflight(args)
    hood = hood_data(args)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(args.output_dir or Path("runs") / "hood" / stamp).resolve()
    if any((output_dir / name).exists() for name in ("config.json", BEST_CHECKPOINT, LAST_CHECKPOINT, SCALERS_FILE)):
        raise FileExistsError(f"Run artifacts already exist in {output_dir}; choose a new --output-dir")
    config = TrainingConfig(output_dir=str(output_dir), seed=args.seed, batch_size=args.batch_size,
                            learning_rate=args.lr, weight_decay=args.weight_decay, num_epochs=args.epochs,
                            **({"device": args.device} if args.device else {}))
    source_dir = completed = None
    if args.resume_from:
        source_dir, completed = check_resume_checkpoint(args, config, output_dir)
    set_seed(config.seed)
    logger = start_logging("train_hood", output_dir)
    run = None
    try:
        kwargs = model_kwargs(args)
        model = build_model(args.model, kwargs)
        title = model_title(args.model, kwargs)
        logger.info("%s: %s", title, kwargs)
        if source_dir is not None:
            logger.info("Resume: %s | completed epochs %s | next epoch %s/%s", args.resume_from, completed,
                        min(completed + 1, config.num_epochs), config.num_epochs)
        logger.info("Output: %s | device: %s", output_dir, config.device)
        run = initialize_wandb(args, run_config(args, hood, config, kwargs), output_dir, logger)

        geometry, manifest, base_deck = HoodGeometry.from_manifest(hood.manifest_path, hood.inp_dir)
        if model.change_path:
            # Step 1 of Deviator's change path: the change-node detector, with design 6's inner panel as reference.
            model.change_detector = DesignChangeDetector(geometry.base_xyz, geometry.faces, kind="shell")
            logger.info("Change-node detector: design 6's inner panel (%s nodes, %s elements) | signature %s",
                        len(geometry.base_xyz), len(geometry.faces), model.change_detector.signature)
        data = load_hood_data(hood, geometry, manifest, include_base=args.train_on_base_design)
        validate_data(data)
        splits = hood_splits(data, args.test_designs, args.val_designs)
        if source_dir is not None and splits != args.resume_splits:
            raise ValueError("The loaded train/validation/test runs differ from the resumed run's split")
        split_of = {sample: name for name, group in splits.items() for sample in group["samples"]}
        pd.DataFrame({"sample": data["samples"], "source_run": data["source_runs"],
                      "design": [design_name(d) for d in data["designs"]],
                      "location": [sample_location(s) for s in data["samples"]],
                      "split": [split_of[s] for s in data["samples"]]}).to_csv(output_dir / "local_edit_samples.csv",
                                                                               index=False)
        base_runs = sum(design == BASE_DESIGN_ID for design in data["designs"])
        if args.train_on_base_design and not base_runs:
            raise ValueError("--train-on-base-design is set, but no design-6 run was loaded")
        logger.info("Inner panel: %s nodes | test %s (%s runs) | validation %s (%s runs) | training %s designs "
                    "(%s runs; design 6 %s)", len(data["meshes"][0]),
                    [design_name(d) for d in splits["test"]["design_ids"]], len(splits["test"]["samples"]),
                    [design_name(d) for d in splits["validation"]["design_ids"]], len(splits["validation"]["samples"]),
                    len(splits["train"]["design_ids"]), len(splits["train"]["samples"]),
                    f"trained on, {base_runs} runs" if base_runs else "not trained on")

        scalers = Scalers.load_from(source_dir / SCALERS_FILE) if source_dir is not None else Scalers()
        sets = {name: subset(data, splits[name]["samples"], scalers) for name in SPLITS}
        if source_dir is None:
            train = sets["train"]
            scalers.fit(train.meshes, train.loads, train.times, train.responses)
        model.set_scalers(scalers.mesh.mean_, scalers.mesh.scale_, scalers.time.mean_[0], scalers.time.scale_[0])

        saved_config = run_config(args, hood, config, kwargs)
        if source_dir is not None:
            saved_config["training"]["resumed_after_epoch"] = completed
        if model.change_path:
            saved_config["design_change"] = register_change_nodes(model, data, splits, scalers, geometry, base_deck,
                                                                  source_dir, output_dir, logger)
        elif args.base_geometry:
            saved_config["base_geometry"] = scalers.fit_displacement(
                geometry.base_xyz, (geometry.mesh(d) for d in splits["train"]["design_ids"]))
            logger.info("Base geometry: %s reads the mesh, each node's displacement from design 6 / %.3f mm and the "
                        "impact location", title, scalers.displacement_scale)
        else:
            logger.info("No change path: %s reads the mesh and the impact location only", title)
        # MeshGraphNet's mesh edges: the inner panel's elements (one set for every design).
        mesh_graphs = register_mesh_graphs(model, data["meshes"], data["designs"], scalers.transform_mesh,
                                           geometry.cells)
        if mesh_graphs is not None:
            model.mesh_graphs.save(output_dir / GRAPH_FILE)
            saved_config["mesh_graphs"] = mesh_graphs
        times, saved_config["prediction_grid"] = prediction_grid(model, data, logger)
        if source_dir is not None and not np.array_equal(times, np.load(source_dir / TIMES_FILE)):
            raise ValueError("The prediction time grid differs from the resumed run's")
        saved_config["parameters"] = {"total": sum(p.numel() for p in model.parameters()),
                                      "node_encoder": model.node_encoder_parameter_count()}
        logger.info("Parameters: %s (node encoder %s: %s)", saved_config["parameters"]["total"],
                    model.node_encoder, saved_config["parameters"]["node_encoder"])
        if model.neighborhood_blocks:
            saved_config["neighbor_graph_cache"] = prepare_model_neighbor_graphs(
                model, scalers, data["meshes"], neighbor_cache_directory(args, hood),
                progress=lambda count, cache: logger.info("Neighbor graphs: %s geometries | built %s | from disk %s",
                                                          count, cache.builds, cache.disk_hits))
        write_json(output_dir / "config.json", saved_config)
        write_json(output_dir / "splits.json", splits)
        scalers.save(output_dir / SCALERS_FILE)
        np.save(output_dir / TIMES_FILE, times, allow_pickle=False)
        run.config.update(saved_config, allow_val_change=True)

        trainer = Trainer(model, make_loader(sets["train"], config.batch_size, shuffle=True, device=config.device),
                          make_loader(sets["validation"], config.batch_size), config, scalers, log=run.log)
        if source_dir is not None:
            trainer.load_checkpoint(args.resume_from)
            run.summary["resumed_after_epoch"] = completed
        history = trainer.train()
        write_json(output_dir / "training_history.json", history)
        run.summary.update({"best_val_loss": history["best_val_loss"], "best_epoch": history["best_epoch"]})
        if not (output_dir / BEST_CHECKPOINT).exists():
            raise RuntimeError("Training produced no finite validation loss; inspect the losses and the data")

        evaluator = Evaluator(model, config, scalers)
        base_curves, base_times = base_reference_curves(hood)
        results = {}
        for label, checkpoint, directory in (("", BEST_CHECKPOINT, output_dir),
                                             ("last_checkpoint/", LAST_CHECKPOINT, output_dir / "last_checkpoint")):
            directory.mkdir(exist_ok=True)
            state = torch.load(output_dir / checkpoint, map_location=config.device, weights_only=True)
            model.load_state_dict(state["model_state_dict"], strict=True)
            evaluated, metrics = {}, {}
            for name in SPLITS:
                metrics[name], predictions, targets = evaluator.evaluate(make_loader(sets[name], config.batch_size))
                export_histories(directory / f"{name}_acceleration_histories.csv", sets[name], predictions, targets)
                evaluated[name] = (sets[name], predictions, targets)
            write_json(directory / "metrics.json", metrics)
            report, runs = local_edit_report(evaluated, base_curves, base_times, hood.manifest_path)
            write_local_edit_report(directory, report, runs)
            run.summary.update(log_values(report["splits"], prefix=label))
            for name in SPLITS:
                logger.info("%s%s", label, summary_line(name, report["splits"][name], "sibling_copy", "HIC15"))
            results["last" if label else "best"] = metrics
        logger.info("Finished. Run artifacts: %s", output_dir)
        return results
    finally:
        if run is not None:
            run.finish(exit_code=0 if sys.exc_info()[0] is None else 1)
        stop_logging(logger)


# ----------------------------------------------------------------------------------- preflight
def preflight(args):
    """Check a training job before its long data load: files, change nodes, split, curves and the GPU."""
    try:
        hood = hood_data(args)
        cuda = (args.device or "").startswith("cuda")
        print(f"Python {platform.python_version()} ({sys.executable}) | PyTorch {torch.__version__}, "
              f"CUDA build {torch.version.cuda}")
        version = re.match(r"^(\d+)\.(\d+)", torch.__version__)
        if not version or tuple(map(int, version.groups())) < (2, 8):
            raise ValueError(f"PyTorch >= 2.8 is required; found {torch.__version__}")
        if cuda and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable in this Python environment")
        geometry, manifest, base_deck = HoodGeometry.from_manifest(hood.manifest_path, hood.inp_dir)
        manifest = dataset_rows(manifest, include_base=True)
        print(f"Base hood: inner panel of {base_deck} ({len(geometry.base_ids)} nodes)")
        base = manifest[manifest["design"] == BASE_DESIGN]
        if sorted(base["location"]) != list(range(1, LOCATIONS + 1)):
            raise ValueError(f"Design 6 must have one run at each of the {LOCATIONS} locations")
        counts = manifest[manifest["design"] != BASE_DESIGN].groupby("design_id").size()
        if (counts != EDITED_LOCATIONS).any():
            raise ValueError(f"Edited designs must have {EDITED_LOCATIONS} runs each: "
                             f"{counts[counts != EDITED_LOCATIONS].to_dict()}")
        missing = [int(run) for run in manifest["run"] if not hood.curve_path(run).is_file()]
        if missing:
            raise ValueError(f"{len(missing)} curve files are missing from {hood.acceleration_dir}, e.g. runs "
                             f"{missing[:5]}")
        designs = sorted(counts.index)
        meshes = {design: geometry.mesh(design) for design in designs}
        print(f"Files: {len(designs)} edited designs x {EDITED_LOCATIONS} runs + design 6 at {LOCATIONS} "
              f"locations; all {len(manifest)} curves present; every change table matches the base deck")
        changes = {}
        if args.model == "deviator" and args.change_path:
            detector = DesignChangeDetector(geometry.base_xyz, geometry.faces, kind="shell")
            changes = {design: detector.detect(mesh, geometry.cells(design)) for design, mesh in meshes.items()}
            empty = [design_name(d) for d, change in changes.items() if not len(change["static"])]
            if empty:
                raise ValueError(f"The change-node detector finds no change in {empty} against design 6")
            tokens = [len(change["static"]) for change in changes.values()]
            print(f"Change-node detector: {min(tokens)}-{max(tokens)} tokens per edited design")
        else:
            print(f"Change-node detector: not used (--model {args.model} has no change path)")

        test, val = set(args.test_designs), set(args.val_designs)
        if (test | val) - set(designs) or not test or not val or test & val:
            raise ValueError("Test and validation designs must be nonempty, disjoint edited designs (1..72)")
        classes = design_classes(Path(hood.manifest_path).parent)
        for label, group in (("test", test), ("validation", val)):
            for design in sorted(group):
                info = classes.loc[design_name(design)]
                print(f"Split: {label} {design_name(design)} | {info['class']} at {info['site']}")
        training = len(designs) - len(test | val)
        print(f"Split: training {training} edited designs ({training * EDITED_LOCATIONS} runs) | design 6 "
              + ("trained on too" if args.train_on_base_design else "not trained on"))

        design = sorted(test)[0]
        row = manifest[manifest["design_id"] == design].iloc[0]
        base_row = base[base["location"] == row["location"]].iloc[0]
        times, acceleration = hood.load_curve(int(row["run"]))
        if not np.array_equal(times, hood.load_curve(int(base_row["run"]))[0]):
            raise ValueError("Edited and design-6 curves are not on the same time grid")
        probe = {"samples": [sample_number(design, int(row["location"]))], "meshes": [meshes[design]],
                 "loads": np.array([[row["x_mm"], row["y_mm"]]], np.float32), "times": [times],
                 "responses": [acceleration]}
        validate_data(probe)
        print(f"Curves: {len(times)} points from {1e3 * times[0]:.2f} to {1e3 * times[-1]:.2f} ms "
              f"(stride {hood.time_subsample_stride}); design 6 on the same grid")
        if cuda:
            gpu_probe(args, probe, design, changes.get(design), geometry, neighbor_cache_directory(args, hood))
        else:
            print("GPU probe: skipped (--device is not cuda)")
        print("Preflight passed.")
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(f"PREFLIGHT FAILED: {error}", file=sys.stderr)
        return 1
    return 0


def gpu_probe(args, probe, design, change, geometry, cache_directory):
    """One forward/backward of a small model with the configured options, on CUDA; every part must get a gradient.

    Mesh, load and time are standardized with this one run's own statistics; nothing reaches
    training except the neighbor graph written to the persistent cache.
    """
    mesh_mm = np.asarray(probe["meshes"][0], dtype=np.float32)
    mean, scale = mesh_mm.mean(axis=0), np.maximum(mesh_mm.std(axis=0), 1e-6)
    mesh = torch.as_tensor((mesh_mm - mean) / scale, device="cuda")
    load = torch.as_tensor((probe["loads"][0] - mean[:2]) / scale[:2], device="cuda").unsqueeze(0)
    times = np.asarray(probe["times"][0], dtype=np.float32)
    time_mean, time_scale = float(times.mean()), max(float(times.std()), 1e-6)
    time = torch.as_tensor((times - time_mean) / time_scale, device="cuda")
    model = build_model(args.model, {**model_kwargs(args), "width": 16, "num_heads": 2, "num_latents": 4,
                                     "latent_layers": 1, "temporal_layers": 1, "dropout": 0.0}).to("cuda")
    model.set_scalers(mean, scale, time_mean, time_scale)
    if model.change_path:
        changes = {design: change, BASE_DESIGN_ID: {"static": np.zeros((0, 6), np.float32)}}
        model.design_changes = DesignChangeTable.from_changes(changes)
        model.design_changes.register(mesh, design)
        model.set_change_displacement_scale(change_displacement_rms(changes, [design]))
    model.register_mesh_graph(mesh, geometry.cells(design))
    if model.neighborhood_blocks:
        model.neighbor_cache.directory = Path(cache_directory)
        model.neighbor_cache.register_geometry(mesh_mm, mesh * model.mesh_scale, model.neighborhood_k)

    def forward(nodes, nodes_mm):
        displacement = torch.as_tensor(nodes_mm - geometry.base_xyz, device="cuda") if args.base_geometry else None
        return model(nodes, torch.zeros(len(nodes), device="cuda", dtype=torch.long), load, time,
                     torch.zeros(len(time), device="cuda", dtype=torch.long), batch_size=1, displacement=displacement)

    prediction = forward(mesh, mesh_mm)
    if prediction.shape != time.shape or not torch.isfinite(prediction).all():
        raise ValueError("GPU probe: the model produced an invalid history")
    prediction.square().mean().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise ValueError("GPU probe: missing or nonfinite gradients")
    if any(p.grad is None for p in model.neighborhood_blocks.parameters()):
        raise ValueError("GPU probe: the neighborhood attention received no gradient")
    if model.baseline_encoder is not None and not any(p.grad is not None and p.grad.abs().sum() > 0
                                                      for p in model.baseline_encoder.parameters()):
        raise ValueError(f"GPU probe: the {model.node_encoder} node encoder received no gradient")
    if any(r.output.weight.grad is None or not r.output.weight.grad.abs().sum() > 0
           for r in getattr(model, "change_readouts", ())):
        raise ValueError("GPU probe: a change readout received no gradient")
    if args.train_on_base_design:
        base_mesh = torch.as_tensor((geometry.mesh(BASE_DESIGN_ID) - mean) / scale, device="cuda")
        if model.change_path:
            model.design_changes.register(base_mesh, BASE_DESIGN_ID)
        if model.neighborhood_blocks:
            model.neighbor_cache.register_geometry(geometry.mesh(BASE_DESIGN_ID), base_mesh * model.mesh_scale,
                                                   model.neighborhood_k)
        model.register_mesh_graph(base_mesh, geometry.cells(BASE_DESIGN_ID))
        with torch.no_grad():
            if not torch.isfinite(forward(base_mesh, geometry.mesh(BASE_DESIGN_ID))).all():
                raise ValueError("GPU probe: design 6 (no change nodes) gave an invalid history")
    torch.cuda.synchronize()
    print(f"GPU: {torch.cuda.get_device_name(0)} | {model_title(args.model, model_kwargs(args))}, node encoder "
          f"{model.node_encoder} | forward/backward passed" + (" | design 6 read" if args.train_on_base_design else ""))
    if model.neighborhood_blocks:
        print(f"Neighbor graph cache: built {model.neighbor_cache.builds} | from disk {model.neighbor_cache.disk_hits}")


if __name__ == "__main__":
    raise SystemExit(0 if (result := main()) is None or not isinstance(result, int) else result)
