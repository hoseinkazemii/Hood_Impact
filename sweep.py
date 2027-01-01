"""Equal-budget hyperparameter sweep of Deviator and the literature baselines on the hood or one benchmark.

Arms: Deviator (this work) and the baselines Transolver, GeoTransolver and MeshGraphNet
(deviator/models). Each arm is trained as it is defined: Deviator with its change path, the
baselines as published (the shared network with their node encoder, no change path, no change
information). The impact (load) location reaches every arm the same way, through the shared
FiLM pooling only.

Protocol (the same for every arm, set once in ``plan``):

1. screen   N random configurations per arm (seeded; one shared search space for the training knobs,
            one space per model), each trained for ``--screen-epochs`` (a short cosine schedule).
   lowlr    optional: the best screen configuration of every arm again, at learning rates below the
            sampled range (``--lrs``) with everything else fixed. It tests whether the range held an
            arm back; its trials then compete in the promotion like the screen's.
   rescreen optional, after lowlr: if an arm's best trial so far is a lowlr one, its other screen
            configurations were judged at rates that do not suit it, so each is run again at that
            learning rate. The same rule for every arm and dataset; these trials compete too.
2. full     the ``--keep`` best screen configurations per arm by best validation loss, retrained for
            the full ``--epochs`` (successive halving with one cut).
3. seeds    the best full configuration per arm, retrained with the other ``--seeds`` (the full run
            is the first seed). The ablation, Deviator without its change path, is trained here with
            Deviator's selected configuration on every seed (not tuned on its own; --no-ablation skips it).
4. report   results.csv (every trial) and summary.csv / summary.md (seeds: mean and std of the
            validation loss and of the held-out metrics); for a benchmark also ood_report.md / .csv,
            one table per held-out group beyond validation (test, ood_combo, ood_extent, siblings)
            with every arm beside the simple references (scripts/benchmark_references.py).
   basegeo  optional side experiment (appendix), after finalize: each baseline's selected
            configuration, not tuned again, on every seed with --base-geometry true: it also reads
            each node's displacement from the base design, the comparison Deviator's change path is
            given. It never enters the selection, summary.* or ood_report.*; report writes it to
            base_geometry.md / .csv (and base_geometry_ood.md / .csv), beside the main arms.

Selection uses only the validation loss (normalized MSE, the trainers' best checkpoint). The test
split is read only by ``report``, after selection. Every trial trains with the same batch size and
epoch budget; ``--max-parameters`` caps the model size of every sampled configuration (resampled if
over).

    python sweep.py plan --sweep /projects/bbqg/$USER/sweeps/hood_v1 --trainer hood --trials 12 --keep 3 \\
        --epochs 100 --screen-epochs 30 --seeds 42 43 44 -- --device cuda --time-subsample-stride 16
    python sweep.py status --sweep DIR       # prints the sbatch line of each unfinished stage
    sbatch --array=0-47 --export=ALL,SWEEP_DIR=DIR,SWEEP_STAGE=screen scripts/sweep.sbatch
    python sweep.py lower-lr --sweep DIR     # optional: screen -> lowlr; status prints its table
    python sweep.py rescreen --sweep DIR     # optional: lowlr -> rescreen, only for the arms the rule names
    python sweep.py promote --sweep DIR      # screen (+ lowlr, rescreen) -> full
    python sweep.py finalize --sweep DIR     # full -> seeds (+ ablation)
    python sweep.py base-geometry --sweep DIR   # optional: selected baselines -> basegeo
    python scripts/benchmark_references.py --sweep DIR   # benchmarks: the references, once
    python sweep.py report --sweep DIR

The printed sbatch lines carry DeltaAI's account and partition when the command runs on DeltaAI
(aarch64). A resubmitted trial that stopped (time limit) continues from its last checkpoint.

Locally (one process, in order): ``python sweep.py run --sweep DIR --stage screen --all``.
Arguments after ``--`` go to every arm's trainer unchanged (data paths, --bundle, --device,
--wandb-project), so they cannot hold one model's own options. W&B: every sweep logs to one project
(deviator); every trial is a run in group <sweep name>, job type = stage, tags arm:<arm> and
model:<model>.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parent
TRAINERS = {"hood": "train_hood.py", "benchmark": "train_benchmark.py"}
STAGES = ("screen", "lowlr", "rescreen", "full", "seeds", "basegeo")
SCREEN_STAGES = ("screen", "lowlr", "rescreen")  # what promote ranks; short runs, never scored on held-out data
SPEC_FILE = "sweep.json"

# The tuned arms (= --model of the trainers), and the ablation trained only in the seeds stage.
ARMS = ("deviator", "transolver", "geotransolver", "meshgraphnet")
ABLATION = "deviator_no_change_path"
ARM_NAMES = {"deviator": "Deviator", ABLATION: "Deviator without its change path (ablation)",
             "transolver": "Transolver", "geotransolver": "GeoTransolver", "meshgraphnet": "MeshGraphNet"}
# The side experiment's arms (stage basegeo): a baseline that also reads the base geometry.
BASE_GEOMETRY_ARMS = {f"{arm}_base_geometry": arm for arm in ARMS if arm != "deviator"}
ARM_NAMES.update({arm: f"{ARM_NAMES[model]} + base geometry" for arm, model in BASE_GEOMETRY_ARMS.items()})

# Training knobs every arm tunes over the same space: (kind, values) with kind log (log-uniform
# between the two values) or choice. Dropout is the shared network's.
TRAINING_SPACE = {
    "lr": ("log", (1e-4, 1e-3)),
    "weight_decay": ("log", (1e-6, 1e-3)),
    "dropout": ("choice", (0.0, 0.1)),
}
# Each model's own space: "training" keys are trainer options (Deviator's node encoder, around run
# 24537698), "options" keys go into --model-options (the baselines, around PhysicsNeMo's defaults).
MODEL_SPACES = {
    "deviator": {"training": {"neighborhood_layers": ("choice", (1, 2, 3)),
                              "neighborhood_k": ("choice", (64, 128, 256))},
                 "options": {}},
    "transolver": {"training": {}, "options": {
        "n_layers": ("choice", (2, 4, 6)), "n_hidden": ("choice", (128, 256)), "n_head": ("choice", (4, 8)),
        "slice_num": ("choice", (16, 32, 64))}},
    "geotransolver": {"training": {}, "options": {
        "n_layers": ("choice", (2, 4, 6)), "n_hidden": ("choice", (128, 256)), "n_head": ("choice", (4, 8)),
        "slice_num": ("choice", (16, 32, 64)),
        "radii": ("choice", ((0.025, 0.125), (0.05, 0.25), (0.1, 0.5))),
        "neighbors_in_radius": ("choice", ((8, 32), (16, 64))), "n_hidden_local": ("choice", (32, 64))}},
    "meshgraphnet": {"training": {}, "options": {
        "processor_size": ("choice", (6, 10, 15)), "hidden": ("choice", (64, 128)),
        "aggregation": ("choice", ("sum", "mean"))}},
}
# MeshGraphNet's "hidden" sets all five hidden widths together, as in PhysicsNeMo's examples.
MGN_HIDDEN_KEYS = ("hidden_dim_processor", "hidden_dim_node_encoder", "hidden_dim_edge_encoder",
                   "hidden_dim_node_decoder")

# The benchmarks' generalization report (ood_report.md): each held-out group beyond validation, as
# named in benchmark_metrics.json, with the arms beside the simple references.
REFERENCES_FILE = "references.json"  # scripts/benchmark_references.py
OOD_GROUPS = {
    "test": "test: designs like the training ones, in distribution",
    "test/seen_positions": "test at the training load positions, in distribution",
    "test/unseen_positions": "test at load positions no training design is solved at",
    "ood_combo": "ood_combo: 3 features at once where training has 1-2, sizes within the training ranges",
    "ood_extent": "ood_extent: 1-2 features, sizes up to 25% past the training ranges",
    "siblings": "siblings: one feature's size in 5 steps, everything else fixed",
}
# (metric, label, format); the siblings group adds the size-sweep scores.
OOD_METRICS = (("effect/effect_r2", "effect R²", "{:.3f}"), ("curve/relative_l2", "relative L2", "{:.4f}"),
               ("effect/change_mae_pct_points", "headline change MAE (pct points)", "{:.2f}"))
SIBLING_METRICS = (("sibling_sweeps/mean_rank_correlation", "rank correlation", "{:.3f}"),
                   ("sibling_sweeps/median_range_ratio", "range ratio", "{:.3f}"))
REFERENCE_NAMES = {"copy_base": "copy the base design", "nearest_design": "nearest training design",
                   "mean_curve": "mean training curve at the load position", "ridge": "ridge on node offsets"}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def arm_seed(seed: int, arm: str) -> int:
    """One random stream per arm, so adding an arm leaves the others' configurations unchanged."""
    return int.from_bytes(f"{seed}:{arm}".encode("utf-8"), "little") % (2 ** 32)


def draw(rng, kind, values):
    if kind == "log":
        low, high = values
        return float(math.exp(rng.uniform(math.log(low), math.log(high))))
    if kind == "choice":
        value = values[int(rng.integers(len(values)))]
        return list(value) if isinstance(value, (tuple, list)) else value
    raise ValueError(f"Unknown search-space kind {kind!r}")


def sample_configuration(rng, model):
    """One random configuration: (trainer options, --model-options)."""
    training = {key: draw(rng, *space) for key, space in TRAINING_SPACE.items()}
    space = MODEL_SPACES[model]
    training.update({key: draw(rng, *values) for key, values in space["training"].items()})
    options = {key: draw(rng, *values) for key, values in space["options"].items()}
    if model == "meshgraphnet":
        hidden = options.pop("hidden")
        options.update({key: hidden for key in MGN_HIDDEN_KEYS})
    return training, options


def arm_model(arm):
    """(--model, change path) of an arm."""
    return ("deviator", False) if arm == ABLATION else (BASE_GEOMETRY_ARMS.get(arm, arm), True)


def trainer_flags(arm, training, options):
    """Command-line flags of a trial (besides seed, epochs and output)."""
    model, change_path = arm_model(arm)
    flags = ["--model", model]
    if options:
        flags += ["--model-options", json.dumps(options, sort_keys=True)]
    for key, value in training.items():
        flags += [f"--{key.replace('_', '-')}", str(value)]
    if not change_path:
        flags += ["--change-path", "false"]
    if arm in BASE_GEOMETRY_ARMS:
        flags += ["--base-geometry", "true"]
    return flags


def parse_trainer(trainer, flags):
    """(model, constructor kwargs) from the trainer's own argument parser: catches bad options at plan time."""
    sys.path.insert(0, str(REPOSITORY))
    from deviator.models import model_kwargs

    if trainer == "hood":
        import train_hood as module
    else:
        import train_benchmark as module
    args = module.parse_args(flags + ["--wandb-mode", "disabled"])
    return args.model, model_kwargs(args)


def count_parameters(model, kwargs):
    from deviator.models import build_model

    network = build_model(model, kwargs)
    return {"total": sum(p.numel() for p in network.parameters()),
            "node_encoder": network.node_encoder_parameter_count()}


def trial_entry(stage, index, arm, training, options, seed, epochs, parent=None):
    trial_id = f"{stage}_{index:03d}_{arm}_s{seed}"
    model, change_path = arm_model(arm)
    return {"id": trial_id, "stage": stage, "arm": arm, "model": model, "change_path": change_path,
            "training": training, "model_options": options, "seed": seed, "epochs": epochs,
            "flags": trainer_flags(arm, training, options), "parent": parent,
            "output_dir": str(Path("trials") / trial_id)}


def stage_file(sweep, stage):
    return Path(sweep) / f"stage_{stage}.json"


def load_stage(sweep, stage):
    path = stage_file(sweep, stage)
    if not path.is_file():
        raise SystemExit(f"No {stage} stage in {sweep}; run the previous step first")
    return read_json(path)


def result_of(sweep, trial):
    path = Path(sweep) / trial["output_dir"] / "sweep_result.json"
    return read_json(path) if path.is_file() else None


# --------------------------------------------------------------------------- commands


def command_plan(args, trainer_args):
    sweep = Path(args.sweep)
    if (sweep / SPEC_FILE).exists():
        raise SystemExit(f"{sweep} already holds a sweep; choose a new --sweep directory")
    arms = args.arms or list(ARMS)
    for arm in arms:
        if arm not in ARMS:
            raise SystemExit(f"Unknown arm {arm!r}; known: {list(ARMS)}")
    if args.screen_epochs > args.epochs:
        raise SystemExit("--screen-epochs must not exceed --epochs")
    owned = sorted({token.split("=", 1)[0] for token in trainer_args}
                   & {"--model", "--model-options", "--change-path", "--base-geometry", "--seed", "--epochs",
                      "--output-dir", "--run-name"})
    if owned:
        raise SystemExit(f"{owned} are set by the sweep for each trial; remove them from the trainer arguments")
    spec = {
        "name": args.name or sweep.name, "trainer": args.trainer, "trainer_script": TRAINERS[args.trainer],
        "trainer_args": trainer_args, "arms": arms, "ablation": not args.no_ablation and "deviator" in arms,
        "trials_per_arm": args.trials, "keep": args.keep, "epochs": args.epochs,
        "screen_epochs": args.screen_epochs, "seeds": args.seeds, "max_parameters": args.max_parameters,
        "sampling_seed": args.sampling_seed,
        "selection": "lowest best validation loss (normalized MSE); the test split is read only by report",
        "impact_conditioning": "identical for every arm: the shared FiLM pooling only",
        "search_space": {"training": TRAINING_SPACE, "models": {arm: MODEL_SPACES[arm] for arm in arms}},
        "created": datetime.now().isoformat(timespec="seconds"), "commit": git_commit(),
    }
    trials = []
    for arm in arms:
        rng = np.random.default_rng(arm_seed(args.sampling_seed, arm))
        drawn, attempts = 0, 0
        while drawn < args.trials:
            attempts += 1
            if attempts > 50 * args.trials:
                raise SystemExit(f"{arm}: fewer than {args.trials} configurations fit --max-parameters "
                                 f"{args.max_parameters}")
            training, options = sample_configuration(rng, arm)
            entry = trial_entry("screen", len(trials), arm, training, options, args.seeds[0], args.screen_epochs)
            model, kwargs = parse_trainer(args.trainer, trainer_args + entry["flags"])
            if model != arm:
                raise SystemExit(f"{arm}: the trainer arguments chose --model {model}")
            entry["parameters"] = count_parameters(model, kwargs)
            if args.max_parameters and entry["parameters"]["total"] > args.max_parameters:
                continue
            trials.append(entry)
            drawn += 1
    sweep.mkdir(parents=True, exist_ok=True)
    write_json(sweep / SPEC_FILE, spec)
    write_json(stage_file(sweep, "screen"), trials)
    print(f"Planned {len(trials)} screen trials ({args.trials} per arm: {', '.join(arms)}) in {sweep}")
    print_submit(sweep, "screen", len(trials))


def command_run(args, trainer_args):
    sweep = Path(args.sweep)
    spec = read_json(sweep / SPEC_FILE)
    trials = load_stage(sweep, args.stage)
    indices = range(len(trials)) if args.all else [args.index]
    for index in indices:
        if not 0 <= index < len(trials):
            raise SystemExit(f"Index {index} is outside the {len(trials)} {args.stage} trials")
        run_trial(sweep, spec, trials[index], trainer_args)


def resumable(directory):
    """Whether a trial directory holds a run that can be continued: its config and a checkpoint."""
    return (directory / "config.json").is_file() and any(
        (directory / name).is_file() for name in ("last_model.pt", "best_model.pt"))


def resume_source(output_dir):
    """The newest earlier attempt of a trial that can be continued (each resumed attempt starts from
    its source's checkpoints, so the newest is the furthest along), or None."""
    attempts = sorted(output_dir.parent.glob(output_dir.name + "_attempt_*"), key=lambda path: path.name,
                      reverse=True)
    return next((path for path in attempts if resumable(path)), None)


def run_trial(sweep, spec, trial, extra_args):
    output_dir = sweep / trial["output_dir"]
    done = result_of(sweep, trial)
    if done is not None and done.get("status") == "ok":
        print(f"{trial['id']}: done before (best validation loss {done['best_val_loss']:.5g}); skipped")
        return done
    if output_dir.exists():
        # A failed or killed attempt: keep it beside the new one, never overwrite.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        shutil.move(str(output_dir), str(output_dir.with_name(output_dir.name + f"_attempt_{stamp}")))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # A stopped attempt (time limit, node failure) is continued from its checkpoint, not restarted.
    source = resume_source(output_dir)
    resume = ["--resume-from", str(source.resolve())] if source is not None else []
    command = [sys.executable, "-u", str(REPOSITORY / spec["trainer_script"]), *spec["trainer_args"],
               *extra_args, *trial["flags"], "--epochs", str(trial["epochs"]), "--seed", str(trial["seed"]),
               *resume, "--output-dir", str(output_dir.resolve()), "--run-name", f"{spec['name']}_{trial['id']}"]
    environment = {**os.environ, "WANDB_RUN_GROUP": spec["name"], "WANDB_JOB_TYPE": trial["stage"],
                   "WANDB_TAGS": f"arm:{trial['arm']},model:{trial['model']}"}
    print("Trial", trial["id"], ":", " ".join(command), flush=True)
    started = time.time()
    returncode = subprocess.run(command, env=environment, cwd=str(REPOSITORY)).returncode
    result = {"id": trial["id"], "status": "failed", "returncode": returncode,
              "wall_seconds": round(time.time() - started, 1), "finished": datetime.now().isoformat(timespec="seconds"),
              "resumed_from": source.name if source is not None else None}
    history_path = output_dir / "training_history.json"
    if returncode == 0 and history_path.is_file():
        history = read_json(history_path)
        losses = [loss for loss in history.get("val_losses", []) if loss is not None and math.isfinite(loss)]
        if losses:
            result.update(status="ok", best_val_loss=float(min(losses)), best_epoch=int(np.argmin(losses)) + 1,
                          epochs_run=len(history.get("val_losses", [])))
    config_path = output_dir / "config.json"
    if config_path.is_file():
        result["parameters"] = read_json(config_path).get("parameters")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "sweep_result.json", result)
    print(f"{trial['id']}: {result['status']} | best validation loss {result.get('best_val_loss')}", flush=True)
    return result


def ranked(sweep, trials):
    """[(best validation loss, trial)] of the trials that finished, best first."""
    scored = []
    for trial in trials:
        result = result_of(sweep, trial)
        if result is not None and result.get("status") == "ok":
            scored.append((result["best_val_loss"], trial))
    return sorted(scored, key=lambda pair: pair[0])


def require_finished(sweep, trials, stage, allow_missing):
    missing = [trial["id"] for trial in trials if result_of(sweep, trial) is None]
    failed = [trial["id"] for trial in trials if (result_of(sweep, trial) or {}).get("status") == "failed"]
    if failed:
        print(f"{len(failed)} {stage} trials failed (ranked last): {failed}")
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} {stage} trials have not finished: {missing[:5]}...; wait, rerun "
                         "them, or pass --allow-missing to rank only the finished ones")


def started(sweep, stage):
    """IDs of a planned stage's trials that have an output folder. Trial IDs repeat when a stage is
    replanned, so a trained trial would pass for a new one with another configuration."""
    trials = load_stage(sweep, stage) if stage_file(sweep, stage).exists() else []
    return [trial["id"] for trial in trials if (Path(sweep) / trial["output_dir"]).exists()]


def command_lower_lr(args, _):
    """The best screen configuration of every arm at learning rates below the sampled range."""
    sweep = Path(args.sweep)
    spec = read_json(sweep / SPEC_FILE)
    screen = load_stage(sweep, "screen")
    require_finished(sweep, screen, "screen", args.allow_missing)
    if stage_file(sweep, "lowlr").exists():
        raise SystemExit("The lowlr stage is planned already; status prints what is left of it")
    lowest = spec["search_space"]["training"]["lr"][1][0]
    if not all(0 < lr < lowest for lr in args.lrs):
        raise SystemExit(f"--lrs must lie below the screen's range, which starts at {lowest:g}")
    trials = []
    for arm in spec["arms"]:
        best = ranked(sweep, [t for t in screen if t["arm"] == arm])
        if not best:
            raise SystemExit(f"{arm}: no screen trial finished")
        loss, parent = best[0]
        for lr in args.lrs:
            entry = trial_entry("lowlr", len(trials), arm, {**parent["training"], "lr": lr},
                                parent["model_options"], parent["seed"], parent["epochs"], parent=parent["id"])
            entry["parameters"] = parent.get("parameters")
            trials.append(entry)
        print(f"{arm}: {parent['id']} (lr {parent['training']['lr']:.3g}, validation loss {loss:.4g}) again at lr "
              f"{', '.join(f'{lr:g}' for lr in args.lrs)}")
    write_json(stage_file(sweep, "lowlr"), trials)
    print_submit(sweep, "lowlr", len(trials))


def print_lower_lr(sweep):
    """The lowlr stage beside the screen trial each arm's runs repeat: validation loss per learning rate."""
    screen = {trial["id"]: trial for trial in load_stage(sweep, "screen")}
    by_arm = {}
    for trial in load_stage(sweep, "lowlr"):
        by_arm.setdefault(trial["arm"], [screen[trial["parent"]]]).append(trial)
    for arm, trials in by_arm.items():
        cells = []
        for trial in trials:
            loss = (result_of(sweep, trial) or {}).get("best_val_loss")
            cells.append(f"lr {trial['training']['lr']:.3g}: {'-' if loss is None else format(loss, '.4g')}")
        print(f"  {arm}: " + " | ".join(cells))


def command_rescreen(args, _):
    """For every arm whose best trial is a lowlr one: its other screen configurations at that learning rate."""
    sweep = Path(args.sweep)
    spec = read_json(sweep / SPEC_FILE)
    screen, low = load_stage(sweep, "screen"), load_stage(sweep, "lowlr")
    require_finished(sweep, screen, "screen", args.allow_missing)
    require_finished(sweep, low, "lowlr", args.allow_missing)
    if stage_file(sweep, "rescreen").exists():
        raise SystemExit("The rescreen stage is planned already; status prints what is left of it")
    if started(sweep, "full"):
        raise SystemExit(f"Full trials have started ({started(sweep, 'full')[:3]}...); the promotion cannot change")
    trials = []
    for arm in spec["arms"]:
        best = ranked(sweep, [t for t in screen + low if t["arm"] == arm])
        if not best:
            raise SystemExit(f"{arm}: no screen trial finished")
        loss, winner = best[0]
        lr = winner["training"]["lr"]
        if winner["stage"] != "lowlr":
            print(f"{arm}: best at lr {lr:.3g}, inside the screen's range; not repeated")
            continue
        others = [t for t in screen if t["arm"] == arm and t["id"] != winner["parent"]]
        for parent in others:
            entry = trial_entry("rescreen", len(trials), arm, {**parent["training"], "lr": lr},
                                parent["model_options"], parent["seed"], parent["epochs"], parent=parent["id"])
            entry["parameters"] = parent.get("parameters")
            trials.append(entry)
        print(f"{arm}: best at lr {lr:g}, below the screen's range (validation loss {loss:.4g}); its other "
              f"{len(others)} screen configurations again at lr {lr:g}")
    if not trials:
        print("No model is best below the screen's range: no rescreen stage, go on with promote")
        return
    write_json(stage_file(sweep, "rescreen"), trials)
    print_submit(sweep, "rescreen", len(trials))


def print_rescreen(sweep):
    """Per arm of the rescreen stage: its best validation loss before the stage and in it."""
    before, trials = load_stage(sweep, "screen") + load_stage(sweep, "lowlr"), load_stage(sweep, "rescreen")
    for arm in dict.fromkeys(trial["arm"] for trial in trials):
        repeated = [t for t in trials if t["arm"] == arm]
        cells = []
        for name, group in (("before", [t for t in before if t["arm"] == arm]),
                            (f"rescreen at lr {repeated[0]['training']['lr']:g}", repeated)):
            best = ranked(sweep, group)
            cells.append(f"{name}: " + (f"{best[0][0]:.4g} ({best[0][1]['id']})" if best else "-"))
        print(f"  {arm}: " + " | ".join(cells))


def command_promote(args, _):
    sweep = Path(args.sweep)
    spec = read_json(sweep / SPEC_FILE)
    screen = []
    for stage in SCREEN_STAGES:
        if stage == "screen" or stage_file(sweep, stage).exists():
            trials = load_stage(sweep, stage)
            require_finished(sweep, trials, stage, args.allow_missing)
            screen += trials
    if stage_file(sweep, "full").exists() and not args.force:
        raise SystemExit("The full stage is planned already (--force replans it)")
    if started(sweep, "full"):
        raise SystemExit(f"Full trials have started ({started(sweep, 'full')[:3]}...); the stage cannot be replanned")
    full = []
    for arm in spec["arms"]:
        best = ranked(sweep, [t for t in screen if t["arm"] == arm])[:spec["keep"]]
        if not best:
            raise SystemExit(f"{arm}: no screen trial finished")
        for loss, trial in best:
            entry = trial_entry("full", len(full), arm, trial["training"], trial["model_options"], trial["seed"],
                                spec["epochs"], parent=trial["id"])
            entry["parameters"] = trial.get("parameters")
            entry["screen_val_loss"] = loss
            full.append(entry)
        print(f"{arm}: promoted {[t['id'] for _, t in best]} (screen validation loss "
              f"{', '.join(f'{loss:.4g}' for loss, _ in best)})")
    write_json(stage_file(sweep, "full"), full)
    print_submit(sweep, "full", len(full))


def command_finalize(args, _):
    sweep = Path(args.sweep)
    spec = read_json(sweep / SPEC_FILE)
    full = load_stage(sweep, "full")
    require_finished(sweep, full, "full", args.allow_missing)
    if stage_file(sweep, "seeds").exists() and not args.force:
        raise SystemExit("The seeds stage is planned already (--force replans it)")
    for stage in ("seeds", "basegeo"):  # both repeat the selected configurations
        if started(sweep, stage):
            raise SystemExit(f"{stage} trials have started ({started(sweep, stage)[:3]}...); the selection stands")
    if stage_file(sweep, "basegeo").exists():
        stage_file(sweep, "basegeo").unlink()
        print("Dropped the basegeo stage planned for the earlier selection; plan it again with base-geometry")
    seeds, selected = [], {}
    for arm in spec["arms"]:
        best = ranked(sweep, [t for t in full if t["arm"] == arm])
        if not best:
            raise SystemExit(f"{arm}: no full trial finished")
        loss, chosen = best[0]
        selected[arm] = {"trial": chosen["id"], "best_val_loss": loss, "training": chosen["training"],
                         "model_options": chosen["model_options"]}
        for seed in spec["seeds"]:
            if seed != chosen["seed"]:  # the full-stage run is this seed
                seeds.append(trial_entry("seeds", len(seeds), arm, chosen["training"], chosen["model_options"],
                                         seed, spec["epochs"], parent=chosen["id"]))
        print(f"{arm}: selected {chosen['id']} (validation loss {loss:.4g})")
    if spec.get("ablation"):
        # Deviator's selected configuration without its change path, on every seed; not tuned on its own.
        chosen = selected["deviator"]
        for seed in spec["seeds"]:
            seeds.append(trial_entry("seeds", len(seeds), ABLATION, chosen["training"], {}, seed, spec["epochs"],
                                     parent=chosen["trial"]))
        print(f"{ABLATION}: Deviator's {chosen['trial']} with --change-path false on seeds {spec['seeds']}")
    write_json(sweep / "selected.json", selected)
    write_json(stage_file(sweep, "seeds"), seeds)
    print_submit(sweep, "seeds", len(seeds))


def command_base_geometry(args, _):
    """The side experiment: every baseline's selected configuration with the base geometry, on every seed."""
    sweep = Path(args.sweep)
    spec = read_json(sweep / SPEC_FILE)
    if not (sweep / "selected.json").is_file():
        raise SystemExit("No configuration is selected yet: run finalize first")
    if started(sweep, "basegeo"):
        raise SystemExit(f"basegeo trials have started ({started(sweep, 'basegeo')[:3]}...); status prints what is left")
    selected, trials = read_json(sweep / "selected.json"), []
    for arm, model in BASE_GEOMETRY_ARMS.items():
        if model in selected:
            chosen = selected[model]
            for seed in spec["seeds"]:
                trials.append(trial_entry("basegeo", len(trials), arm, chosen["training"], chosen["model_options"],
                                          seed, spec["epochs"], parent=chosen["trial"]))
            print(f"{arm}: {chosen['trial']} with --base-geometry true on seeds {spec['seeds']}")
    if not trials:
        raise SystemExit("This sweep has no baseline to give the base geometry to")
    write_json(stage_file(sweep, "basegeo"), trials)
    print_submit(sweep, "basegeo", len(trials))


def held_out_metrics(trainer, output_dir):
    """Headline held-out metrics of a finished run (best-validation checkpoint)."""
    from deviator.metrics.scores import log_values

    path = Path(output_dir) / ("local_edit_metrics.json" if trainer == "hood" else "benchmark_metrics.json")
    if not path.is_file():
        return {}
    payload = read_json(path)
    # The same layout for both (deviator.metrics.scores): every held-out split's scores and baselines.
    splits = payload["splits"] if trainer == "hood" else payload
    return log_values({name: entry for name, entry in splits.items() if name != "train"})


def command_report(args, _):
    import pandas as pd

    sweep = Path(args.sweep)
    spec = read_json(sweep / SPEC_FILE)
    rows = []
    for stage in STAGES:
        if not stage_file(sweep, stage).exists():
            continue
        for trial in load_stage(sweep, stage):
            result = result_of(sweep, trial) or {"status": "pending"}
            # The trained model's own count (the trainer saves it); the planned one before it ran.
            parameters = result.get("parameters") or trial.get("parameters") or {}
            row = {"stage": stage, "id": trial["id"], "arm": trial["arm"], "model": trial["model"],
                   "change_path": trial["change_path"], "seed": trial["seed"], "epochs": trial["epochs"],
                   "status": result["status"], "best_val_loss": result.get("best_val_loss"),
                   "best_epoch": result.get("best_epoch"), "wall_hours": (result.get("wall_seconds") or 0) / 3600,
                   "parameters": parameters.get("total"),
                   "node_encoder_parameters": parameters.get("node_encoder"),
                   "config": json.dumps({**trial["training"], **trial["model_options"]}, sort_keys=True)}
            if stage not in SCREEN_STAGES and result["status"] == "ok":
                row.update(held_out_metrics(spec["trainer"], sweep / trial["output_dir"]))
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(sweep / "results.csv", index=False)
    # The selected configuration of each arm on every seed: its full-stage run + seed runs (+ the ablation).
    selected = read_json(sweep / "selected.json") if (sweep / "selected.json").is_file() else {}
    final = table[(table["status"] == "ok") & (
        (table["stage"] == "seeds") | table["id"].isin([entry["trial"] for entry in selected.values()]))]
    if final.empty:
        print(f"Wrote {sweep / 'results.csv'} ({len(table)} trials); no finished seed runs to summarize yet")
        return
    order = [arm for arm in dict.fromkeys(("deviator", ABLATION, *ARMS)) if arm in set(final["arm"])]
    summary, rows = summarize(final, order)
    summary.to_csv(sweep / "summary.csv", index=False)
    ablation = " The ablation is Deviator's selected configuration without its change path." if spec.get(
        "ablation") else ""
    extra = (len(load_stage(sweep, "lowlr")) // len(spec["arms"]) if stage_file(sweep, "lowlr").exists() else 0)
    lower = f" (+ {extra} at lower learning rates)" if extra else ""
    repeated = load_stage(sweep, "rescreen") if stage_file(sweep, "rescreen").exists() else []
    again = "".join(f" {ARM_NAMES[arm]}, best below the screen's learning rates, also ran its other screen "
                    f"configurations at lr {next(t for t in repeated if t['arm'] == arm)['training']['lr']:g}."
                    for arm in dict.fromkeys(t["arm"] for t in repeated))
    lines = [f"# Sweep {spec['name']} ({spec['trainer']})", "",
             f"{spec['trials_per_arm']} screen trials per arm{lower} x {spec['screen_epochs']} epochs, best "
             f"{spec['keep']} retrained for {spec['epochs']} epochs, best of those on seeds {spec['seeds']}. "
             f"Selection: validation loss only.{again}{ablation}", "", *rows]
    (sweep / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if spec["trainer"] == "benchmark":
        write_ood_report(sweep, spec, final, order)
    side = table[(table["status"] == "ok") & (table["stage"] == "basegeo")]
    if not side.empty:
        write_base_geometry_report(sweep, spec, pd.concat([final, side], ignore_index=True), order)


def summarize(final, order):
    """(table, markdown rows) of the finished runs ``final``: per arm, in ``order``, the mean and std over
    its seeds of the validation loss and every held-out metric; the markdown shows the headline ones."""
    import pandas as pd

    metric_columns = [c for c in final.columns if c == "best_val_loss" or "/" in c]
    grouped = final.groupby("arm")
    summary = grouped[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "seeds", grouped.size())
    summary.insert(1, "parameters", grouped["parameters"].first())
    summary = summary.loc[order].reset_index()
    summary.insert(1, "name", summary["arm"].map(ARM_NAMES))
    headline = [c for c in ("best_val_loss", "test/effect/effect_r2", "test/curve/relative_l2",
                            "test/effect/change_mae_pct_points") if c in metric_columns]
    lines = ["| model | seeds | parameters | " + " | ".join(headline) + " |", "|---|---|---|" + "---|" * len(headline)]
    for _, row in summary.iterrows():
        cells = [f"{row[f'{m}_mean']:.4g} ± {row[f'{m}_std']:.2g}" if np.isfinite(row[f"{m}_std"])
                 else f"{row[f'{m}_mean']:.4g}" for m in headline]
        count = f"{int(row['parameters']):,}" if pd.notna(row["parameters"]) else "?"
        lines.append(f"| {row['name']} | {row['seeds']} | {count} | " + " | ".join(cells) + " |")
    return summary, lines


def write_base_geometry_report(sweep, spec, runs, main_order):
    """base_geometry.md / .csv: the main arms' runs and the side experiment's together, each baseline
    followed by itself with the base geometry; for a benchmark also base_geometry_ood.md / .csv."""
    variants = {model: arm for arm, model in BASE_GEOMETRY_ARMS.items() if arm in set(runs["arm"])}
    order = []
    for arm in main_order:
        order += [arm] + ([variants[arm]] if arm in variants else [])
    summary, rows = summarize(runs, order)
    summary.to_csv(sweep / "base_geometry.csv", index=False)
    lines = [f"# Sweep {spec['name']}: baselines given the base geometry (side experiment)", "",
             "\"+ base geometry\": the baseline also reads each node's displacement from the same node of the base "
             "design, with the configuration selected without it (not tuned again). Deviator's change path finds the "
             "changed nodes without node correspondence. The main comparison is summary.md.", "", *rows]
    (sweep / "base_geometry.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    if spec["trainer"] == "benchmark":
        write_ood_report(sweep, spec, runs, order, "base_geometry_ood", ", with the base-geometry side experiment")


def lookup(entry, path):
    """entry["a"]["b"] for path "a/b"; None if a key is missing."""
    for key in path.split("/"):
        entry = entry.get(key) if isinstance(entry, dict) else None
    return entry


def reference_rows(final, references, group, metrics):
    """[(reference, {metric: value})] on one group: from references.json, or without it the two
    baselines every trial scores itself (copying the base, the nearest training design)."""
    if references is not None:
        entries = references.get(group, {}).get("references", {})
        return [(name, {metric: lookup(entries[name], metric) for metric, _, _ in metrics})
                for name in REFERENCE_NAMES if name in entries]
    rows = []
    for name in ("copy_base", "nearest_design"):
        values = {}
        for metric, _, _ in metrics:
            column = f"{group}/baselines/{name}/{metric}"
            finite = final[column].dropna() if column in final else []
            values[metric] = float(finite.iloc[0]) if len(finite) else None
        if any(value is not None for value in values.values()):
            rows.append((name, values))
    return rows


def write_ood_report(sweep, spec, final, order, stem="ood_report", title=""):
    """<stem>.md / .csv of a benchmark sweep: one table per held-out group beyond validation,
    every arm (mean ± std over its seeds) beside the simple references."""
    import pandas as pd

    groups = [group for group in OOD_GROUPS if f"{group}/runs" in final.columns]
    if "test/seen_positions" in groups:
        groups.remove("test")  # shown as its seen and unseen load positions
    if not groups:
        return
    path = sweep / REFERENCES_FILE
    payload = read_json(path) if path.is_file() else None
    references = payload["groups"] if payload else None
    source = (f"{REFERENCES_FILE} (scripts/benchmark_references.py; ridge: {payload['ridge']['components']} "
              f"components, alpha {payload['ridge']['alpha']:g}, chosen on validation)" if payload else
              "the trials' own baselines only; run scripts/benchmark_references.py for the mean curve and the ridge")
    lines = [f"# Sweep {spec['name']}: held-out generalization{title}", "",
             f"Each arm: its selected configuration (by validation loss only) on seeds {spec['seeds']}, mean ± std. "
             "No group below was used for training or selection. effect R²: 0 = copying the base design, "
             f"1 = perfect. References in italics, from {source}."]
    records = []
    for group in groups:
        metrics = OOD_METRICS + (SIBLING_METRICS if group == "siblings" else ())
        runs = final[f"{group}/runs"].dropna()
        lines += ["", f"## {OOD_GROUPS[group]} ({int(runs.iloc[0]):,} runs)", "",
                  "| | seeds | " + " | ".join(label for _, label, _ in metrics) + " |",
                  "|---|---|" + "---|" * len(metrics)]
        for arm in order:
            trials = final[final["arm"] == arm]
            record, cells = {"group": group, "name": ARM_NAMES[arm], "kind": "model", "seeds": len(trials)}, []
            for metric, _, form in metrics:
                column = f"{group}/{metric}"
                values = trials[column].dropna() if column in trials else pd.Series(dtype=float)
                mean, std = (values.mean(), values.std()) if len(values) else (np.nan, np.nan)
                record[f"{metric}_mean"], record[f"{metric}_std"] = mean, std
                cells.append("–" if not np.isfinite(mean) else
                             form.format(mean) + (f" ± {form.format(std)}" if np.isfinite(std) else ""))
            records.append(record)
            lines.append(f"| {ARM_NAMES[arm]} | {len(trials)} | " + " | ".join(cells) + " |")
        for name, values in reference_rows(final, references, group, metrics):
            record, cells = {"group": group, "name": REFERENCE_NAMES[name], "kind": "reference"}, []
            for metric, _, form in metrics:
                value = values.get(metric)
                finite = value is not None and np.isfinite(value)
                record[f"{metric}_mean"] = value if finite else np.nan
                cells.append(form.format(value) if finite else "–")
            records.append(record)
            lines.append(f"| *{REFERENCE_NAMES[name]}* | – | " + " | ".join(cells) + " |")
    pd.DataFrame(records).to_csv(sweep / f"{stem}.csv", index=False)
    (sweep / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def command_status(args, _):
    sweep = Path(args.sweep)
    for stage in STAGES:
        if not stage_file(sweep, stage).exists():
            continue
        trials = load_stage(sweep, stage)
        states = [(result_of(sweep, t) or {"status": "pending"})["status"] for t in trials]
        print(f"{stage}: {len(trials)} trials | " + ", ".join(f"{s} {states.count(s)}" for s in sorted(set(states))))
        pending = [i for i, s in enumerate(states) if s != "ok"]
        if pending:
            print_submit(sweep, stage, len(trials), pending)
        if stage == "lowlr":
            print_lower_lr(sweep)
        if stage == "rescreen":
            print_rescreen(sweep)


# sbatch options of the cluster this runs on: scripts/sweep.sbatch defaults to Delta's A40s; DeltaAI
# (aarch64, GH200) needs its own account and partition.
CLUSTER_SBATCH = {"x86_64": "", "aarch64": "--account=bbqg-dtai-gh --partition=ghx4 "}


def print_submit(sweep, stage, count, indices=None):
    indices = list(range(count)) if indices is None else indices
    array = compress(indices)
    cluster = CLUSTER_SBATCH.get(platform.machine().lower(), "")
    print(f"  submit: sbatch {cluster}--array={array} --export=ALL,SWEEP_DIR={os.path.abspath(sweep)},"
          f"SWEEP_STAGE={stage} scripts/sweep.sbatch")


def compress(indices):
    """0,1,2,5,7,8 -> '0-2,5,7-8' (Slurm array syntax)."""
    parts, start = [], None
    for i, value in enumerate(indices):
        if start is None:
            start = value
        if i + 1 == len(indices) or indices[i + 1] != value + 1:
            parts.append(str(start) if start == value else f"{start}-{value}")
            start = None
    return ",".join(parts)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPOSITORY,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    trainer_args = []
    if "--" in argv:
        split = argv.index("--")
        argv, trainer_args = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="sample the screen stage")
    plan.add_argument("--sweep", required=True, help="new sweep directory, e.g. runs/sweeps/hood_v1")
    plan.add_argument("--name", help="W&B group (default: the directory name)")
    plan.add_argument("--trainer", choices=sorted(TRAINERS), required=True)
    plan.add_argument("--arms", nargs="+", help=f"default: all of {list(ARMS)}")
    plan.add_argument("--trials", type=int, default=12, help="screen configurations per arm (equal budget)")
    plan.add_argument("--keep", type=int, default=3, help="screen configurations per arm retrained in full")
    plan.add_argument("--epochs", type=int, default=100)
    plan.add_argument("--screen-epochs", type=int, default=30)
    plan.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    plan.add_argument("--no-ablation", action="store_true",
                      help="skip Deviator without its change path in the seeds stage")
    plan.add_argument("--max-parameters", type=int, help="cap on every sampled model's parameter count")
    plan.add_argument("--sampling-seed", type=int, default=0)
    run = commands.add_parser("run", help="train trials of one stage (a Slurm array task runs one)")
    run.add_argument("--sweep", required=True)
    run.add_argument("--stage", choices=STAGES, required=True)
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--index", type=int)
    which.add_argument("--all", action="store_true")
    for name, helptext in (("promote", "screen -> full"), ("finalize", "full -> seeds (+ ablation)")):
        command = commands.add_parser(name, help=helptext)
        command.add_argument("--sweep", required=True)
        command.add_argument("--allow-missing", action="store_true")
        command.add_argument("--force", action="store_true")
    lower = commands.add_parser("lower-lr", help="screen -> lowlr: each arm's best configuration at lower lr")
    lower.add_argument("--sweep", required=True)
    lower.add_argument("--lrs", type=float, nargs="+", default=[5e-5, 2e-5])
    lower.add_argument("--allow-missing", action="store_true")
    again = commands.add_parser("rescreen", help="lowlr -> rescreen: the other configurations of an arm that is best "
                                                 "below the screen's learning rates")
    again.add_argument("--sweep", required=True)
    again.add_argument("--allow-missing", action="store_true")
    commands.add_parser("base-geometry", help="selected baselines -> basegeo: also given the base geometry "
                                              "(side experiment)").add_argument("--sweep", required=True)
    for name in ("report", "status"):
        commands.add_parser(name).add_argument("--sweep", required=True)
    args = parser.parse_args(argv)
    if trainer_args and args.command not in ("plan", "run"):
        parser.error("trainer arguments after -- belong to plan (or run)")
    handler = {"plan": command_plan, "run": command_run, "promote": command_promote, "finalize": command_finalize,
               "lower-lr": command_lower_lr, "rescreen": command_rescreen, "base-geometry": command_base_geometry,
               "report": command_report, "status": command_status}[args.command]
    handler(args, trainer_args)


if __name__ == "__main__":
    main()
