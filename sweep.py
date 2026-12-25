"""Equal-budget hyperparameter sweep of Deviator and the literature baselines on the hood or one benchmark.

Arms: Deviator (this work) and the baselines Transolver, GeoTransolver and MeshGraphNet
(deviator/models). Each arm is trained as it is defined: Deviator with its change path, the
baselines as published (the shared network with their node encoder, no change path, no change
information). The impact (load) location reaches every arm the same way, through the shared
FiLM pooling only.

Protocol (the same for every arm, set once in ``plan``):

1. screen   N random configurations per arm (seeded; one shared search space for the training knobs,
            one space per model), each trained for ``--screen-epochs`` (a short cosine schedule).
2. full     the ``--keep`` best screen configurations per arm by best validation loss, retrained for
            the full ``--epochs`` (successive halving with one cut).
3. seeds    the best full configuration per arm, retrained with the other ``--seeds`` (the full run
            is the first seed). The ablation, Deviator without its change path, is trained here with
            Deviator's selected configuration on every seed (not tuned on its own; --no-ablation skips it).
4. report   results.csv (every trial) and summary.csv / summary.md (seeds: mean and std of the
            validation loss and of the held-out metrics).

Selection uses only the validation loss (normalized MSE, the trainers' best checkpoint). The test
split is read only by ``report``, after selection. Every trial trains with the same batch size and
epoch budget; ``--max-parameters`` caps the model size of every sampled configuration (resampled if
over).

    python sweep.py plan --sweep /projects/bbqg/$USER/sweeps/hood_v1 --trainer hood --trials 12 --keep 3 \\
        --epochs 100 --screen-epochs 30 --seeds 42 43 44 -- --device cuda --time-subsample-stride 16
    python sweep.py status --sweep DIR       # prints the sbatch line of each unfinished stage
    sbatch --array=0-47 --export=ALL,SWEEP_DIR=DIR,SWEEP_STAGE=screen scripts/sweep.sbatch
    python sweep.py promote --sweep DIR      # screen -> full
    python sweep.py finalize --sweep DIR     # full -> seeds (+ ablation)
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
STAGES = ("screen", "full", "seeds")
SPEC_FILE = "sweep.json"

# The tuned arms (= --model of the trainers), and the ablation trained only in the seeds stage.
ARMS = ("deviator", "transolver", "geotransolver", "meshgraphnet")
ABLATION = "deviator_no_change_path"
ARM_NAMES = {"deviator": "Deviator", ABLATION: "Deviator without its change path (ablation)",
             "transolver": "Transolver", "geotransolver": "GeoTransolver", "meshgraphnet": "MeshGraphNet"}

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
    return ("deviator", False) if arm == ABLATION else (arm, True)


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
                   & {"--model", "--model-options", "--change-path", "--seed", "--epochs", "--output-dir", "--run-name"})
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


def command_promote(args, _):
    sweep = Path(args.sweep)
    spec = read_json(sweep / SPEC_FILE)
    screen = load_stage(sweep, "screen")
    require_finished(sweep, screen, "screen", args.allow_missing)
    if stage_file(sweep, "full").exists() and not args.force:
        raise SystemExit("The full stage is planned already (--force replans it)")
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
            if stage != "screen" and result["status"] == "ok":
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
    metric_columns = [c for c in final.columns if c == "best_val_loss" or "/" in c]
    order = [arm for arm in ("deviator", ABLATION, *ARMS) if arm in set(final["arm"])]
    grouped = final.groupby("arm")
    summary = grouped[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "seeds", grouped.size())
    summary.insert(1, "parameters", grouped["parameters"].first())
    summary = summary.loc[list(dict.fromkeys(order))].reset_index()
    summary.insert(1, "name", summary["arm"].map(ARM_NAMES))
    summary.to_csv(sweep / "summary.csv", index=False)
    headline = [c for c in ("best_val_loss", "test/effect/effect_r2", "test/curve/relative_l2",
                            "test/effect/change_mae_pct_points") if c in metric_columns]
    ablation = " The ablation is Deviator's selected configuration without its change path." if spec.get(
        "ablation") else ""
    lines = [f"# Sweep {spec['name']} ({spec['trainer']})", "",
             f"{spec['trials_per_arm']} screen trials per arm x {spec['screen_epochs']} epochs, best "
             f"{spec['keep']} retrained for {spec['epochs']} epochs, best of those on seeds {spec['seeds']}. "
             f"Selection: validation loss only.{ablation}", "",
             "| model | seeds | parameters | " + " | ".join(headline) + " |",
             "|---|---|---|" + "---|" * len(headline)]
    for _, row in summary.iterrows():
        cells = [f"{row[f'{m}_mean']:.4g} ± {row[f'{m}_std']:.2g}" if np.isfinite(row[f"{m}_std"])
                 else f"{row[f'{m}_mean']:.4g}" for m in headline]
        count = f"{int(row['parameters']):,}" if pd.notna(row["parameters"]) else "?"
        lines.append(f"| {row['name']} | {row['seeds']} | {count} | " + " | ".join(cells) + " |")
    (sweep / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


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
    for name in ("report", "status"):
        commands.add_parser(name).add_argument("--sweep", required=True)
    args = parser.parse_args(argv)
    if trainer_args and args.command not in ("plan", "run"):
        parser.error("trainer arguments after -- belong to plan (or run)")
    handler = {"plan": command_plan, "run": command_run, "promote": command_promote, "finalize": command_finalize,
               "report": command_report, "status": command_status}[args.command]
    handler(args, trainer_args)


if __name__ == "__main__":
    main()
