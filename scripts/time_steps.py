"""Time the sweep's models on this machine's GPU, and estimate the sweep's GPU-hours and --time.

    python scripts/time_steps.py --trainer benchmark -- --device cuda --bundle .../B3_bundle.npz
    python scripts/time_steps.py --trainer hood --configs defaults -- --device cuda
    python scripts/time_steps.py --trainer benchmark --sweep DIR -- --device cuda --bundle ...

Each configuration goes through the trainer's own setup (train_hood.py / train_benchmark.py
main: data, scalers, change nodes, mesh graphs, neighbor graphs, loaders with the trainer's
batch size and per-epoch budget); only Trainer.train is replaced by a timer: warm-up steps,
then --steps training steps (loader + forward + backward + clipping + AdamW, as in training)
and --val-batches validation batches. The data are loaded once and reused across
configurations. Nothing is trained; the per-configuration run folders are deleted.

Configurations (--configs): planned (default) = every distinct architecture that `sweep.py
plan` draws (sampling seed 0, --trials per arm); defaults = each model's defaults; or --sweep
DIR to time a planned sweep's own screen trials. Learning rate, weight decay and dropout do
not change the step time, so configurations that differ only in them are timed once.

The estimate: run = startup + epochs x (training batches x step + validation batches x batch)
+ the final evaluation (best and last checkpoint over every evaluated run). Screen: every
planned trial at --screen-epochs; full and seeds at --epochs: typical = the arm's mean planned
configuration, worst = its slowest (the selected one is not known before the screen). The
ablation is counted at Deviator's time. --charge converts GPU-hours to allocation units
(Delta A40 0.5, A100 1, H200 3 per GPU-hour; DeltaAI 1 per GH200-hour). The JSON lines
(--out) keep every measurement.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import shutil
import statistics
import sys
import time
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

import sweep  # noqa: E402
from deviator.training import Trainer, forward_batch  # noqa: E402

SPEED_KNOBS = ("lr", "weight_decay", "dropout")  # sampled, but no effect on the step time


class TimingDone(Exception):
    """Raised by the replaced Trainer.train with its measurements, to stop the trainer's main."""

    def __init__(self, record):
        super().__init__("timing done")
        self.record = record


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    trainer_args = []
    if "--" in argv:
        split = argv.index("--")
        argv, trainer_args = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trainer", choices=sorted(sweep.TRAINERS), required=True)
    parser.add_argument("--configs", choices=("planned", "defaults"), default="planned")
    parser.add_argument("--sweep", help="time this planned sweep's screen trials (and take its epochs, trials, "
                                        "keep and seeds)")
    parser.add_argument("--arms", nargs="+", default=list(sweep.ARMS))
    parser.add_argument("--trials", type=int, default=12, help="planned configurations per arm")
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--screen-epochs", type=int, default=30)
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=3, help="seeds of the selected configuration")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--val-batches", type=int, default=10)
    parser.add_argument("--charge", type=float, default=1.0, help="allocation units per GPU-hour")
    parser.add_argument("--out", help="JSON lines of the measurements (default runs/timing/<host>_<stamp>.jsonl)")
    parser.add_argument("--keep-runs", action="store_true", help="keep the per-configuration run folders")
    args = parser.parse_args(argv)
    if sweep.ABLATION in args.arms or any(arm not in sweep.ARMS for arm in args.arms):
        parser.error(f"--arms takes {list(sweep.ARMS)}")
    owned = sorted({token.split("=", 1)[0] for token in trainer_args}
                   & {"--model", "--model-options", "--change-path", "--output-dir", "--resume-from"})
    if owned:
        parser.error(f"{owned} are set for each configuration; remove them from the trainer arguments")
    return args, trainer_args


# ------------------------------------------------------------------------------ configurations
def architecture(arm, training, options):
    return {"arm": arm, **{k: v for k, v in training.items() if k not in SPEED_KNOBS}, **options}


def configurations(args):
    """[{label, arm, flags, architecture, trials}] to time; trials = the planned trials it stands for."""
    if args.sweep:
        spec = sweep.read_json(Path(args.sweep) / sweep.SPEC_FILE)
        args.arms, args.trials, args.keep = spec["arms"], spec["trials_per_arm"], spec["keep"]
        args.epochs, args.screen_epochs, args.seeds = spec["epochs"], spec["screen_epochs"], len(spec["seeds"])
        drawn = [(t["arm"], t["training"], t["model_options"]) for t in sweep.load_stage(args.sweep, "screen")]
    elif args.configs == "defaults":
        drawn = [(arm, {}, {}) for arm in args.arms]
    else:
        drawn = []
        for arm in args.arms:
            rng = np.random.default_rng(sweep.arm_seed(args.sampling_seed, arm))
            drawn += [(arm, *sweep.sample_configuration(rng, arm)) for _ in range(args.trials)]
    out = {}
    for arm, training, options in drawn:
        key = json.dumps(architecture(arm, training, options), sort_keys=True)
        if key not in out:
            out[key] = {"label": f"{arm}_{sum(c['arm'] == arm for c in out.values()) + 1:02d}", "arm": arm,
                        "flags": sweep.trainer_flags(arm, training, options),
                        "architecture": architecture(arm, training, options), "trials": 0}
        out[key]["trials"] += 1
    if args.configs == "defaults" and not args.sweep:
        for config in out.values():
            config["trials"] = args.trials  # the defaults stand in for every planned trial of their arm
    # Round-robin over the arms, so a job cut short has measured every arm.
    by_arm = [[c for c in out.values() if c["arm"] == arm] for arm in dict.fromkeys(c["arm"] for c in out.values())]
    return [c for group in zip_longest(*by_arm) for c in group if c is not None]


# ------------------------------------------------------------------------------------ measuring
def measure(trainer, args):
    """Mean seconds per training step and per validation batch of the trainer's own loaders."""
    device = trainer.config.device
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    sampler = getattr(trainer.train_loader, "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(0)
    trainer.model.train()
    batches, step_seconds, nodes = iter(trainer.train_loader), [], []
    for _ in range(min(args.warmup + args.steps, len(trainer.train_loader))):
        sync()
        started = time.perf_counter()
        batch = next(batches)
        trainer.optimizer.zero_grad()
        prediction, target = forward_batch(trainer.model, batch, device)
        loss = trainer.criterion(prediction, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), max_norm=1.0)
        trainer.optimizer.step()
        loss.item()
        sync()
        step_seconds.append(time.perf_counter() - started)
        nodes.append(len(batch["mesh"]) / batch["batch_size"])
    trainer.model.eval()
    batches, val_seconds = iter(trainer.val_loader), []
    with torch.no_grad():
        for _ in range(min(2 + args.val_batches, len(trainer.val_loader))):
            sync()
            started = time.perf_counter()
            batch = next(batches)
            prediction, target = forward_batch(trainer.model, batch, device)
            trainer.scalers.inverse_transform_response(prediction.cpu().numpy())
            trainer.scalers.inverse_transform_response(target.cpu().numpy())
            sync()
            val_seconds.append(time.perf_counter() - started)
    timed_steps = step_seconds[args.warmup:] or step_seconds
    timed_val = val_seconds[2:] or val_seconds
    return {"train_step_s": statistics.fmean(timed_steps), "train_step_median_s": statistics.median(timed_steps),
            "val_batch_s": statistics.fmean(timed_val), "steps_timed": len(timed_steps),
            "val_batches_timed": len(timed_val), "nodes_per_run": round(statistics.fmean(nodes)),
            "train_batches_per_epoch": len(trainer.train_loader), "val_batches_per_epoch": len(trainer.val_loader),
            "peak_gib": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if cuda else None}


def final_evaluation_batches(trainer_name, output_dir, batch_size):
    """Batches of the final evaluation, both checkpoints (the trainers score best and last)."""
    splits = json.loads((output_dir / "splits.json").read_text())
    if trainer_name == "hood":
        runs = [len(group["samples"]) for group in splits.values()]
    else:
        config = json.loads((output_dir / "config.json").read_text())
        train_eval = config["training"]["train_eval_runs"]
        runs = [min(len(splits["train"]["samples"]), train_eval)]
        runs += [len(group["samples"]) for name, group in splits.items() if name != "train"]
    return 2 * sum(math.ceil(count / batch_size) for count in runs)


class DataCache:
    """The trainers' data loaders, loaded once: every configuration reads the same runs."""

    def __init__(self, module, trainer_name):
        self.module, self.trainer_name, self.cache, self.load_seconds = module, trainer_name, {}, 0.0

    def wrap(self, name, key_of):
        original = getattr(self.module, name)

        def cached(*args, **kwargs):
            key = (name, key_of(*args, **kwargs))
            if key in self.cache:
                return self.cache[key]
            started = time.perf_counter()
            self.cache[key] = original(*args, **kwargs)
            self.load_seconds += time.perf_counter() - started
            return self.cache[key]
        return mock.patch.object(self.module, name, cached)

    def patches(self):
        if self.trainer_name == "hood":
            return [self.wrap("load_hood_data", lambda hood, geometry, manifest, include_base=False:
                              (repr(hood), include_base))]
        return [self.wrap("BenchmarkBundle", lambda path: str(Path(path).resolve())),
                # The bundle object is the cached one, so its id names it.
                self.wrap("load_benchmark_data", lambda bundle, include_base=False, max_runs_per_split=None, seed=0:
                          (id(bundle), include_base, max_runs_per_split, seed if max_runs_per_split else None))]


def time_configuration(config, args, trainer_args, module, data_cache, run_root):
    output_dir = run_root / config["label"]
    argv = [*trainer_args, *config["flags"], "--output-dir", str(output_dir), "--wandb-mode", "disabled"]

    def timed_train(trainer):
        started = time.perf_counter()
        record = measure(trainer, args)
        record["final_eval_batches"] = final_evaluation_batches(args.trainer, output_dir, trainer.config.batch_size)
        record["parameters"] = sum(p.numel() for p in trainer.model.parameters())
        record["measure_s"] = time.perf_counter() - started
        raise TimingDone(record)

    record = {"label": config["label"], "arm": config["arm"], "architecture": config["architecture"],
              "trials": config["trials"], "flags": config["flags"]}
    loaded = data_cache.load_seconds
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        with mock.patch.object(Trainer, "train", timed_train):
            module.main(argv)
        record["status"] = "error: the trainer returned without training"
    except TimingDone as done:
        record.update(done.record, status="ok")
    except torch.cuda.OutOfMemoryError:
        record["status"] = "out of memory"
    except Exception as error:  # one failing configuration must not end the job
        record["status"] = f"error: {type(error).__name__}: {error}"
    # A real run's startup: this configuration's setup (without the timing) with the full data load,
    # which only the first configuration paid.
    own_load = data_cache.load_seconds - loaded
    setup = time.perf_counter() - started - record.get("measure_s", 0.0) - own_load
    record["startup_s"] = round(setup + data_cache.load_seconds, 1)
    if not args.keep_runs:
        shutil.rmtree(output_dir, ignore_errors=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


# ------------------------------------------------------------------------------------ estimating
def run_hours(record, epochs):
    epoch = (record["train_batches_per_epoch"] * record["train_step_s"]
             + record["val_batches_per_epoch"] * record["val_batch_s"])
    return (record["startup_s"] + epochs * epoch + record["final_eval_batches"] * record["val_batch_s"]) / 3600


def estimate(records, args):
    """GPU-hours of each stage (typical, worst) and a --time per stage."""
    ok = [r for r in records if r["status"] == "ok"]
    arms = sorted({r["arm"] for r in ok}, key=list(sweep.ARMS).index)
    planned = {arm: [r for r in ok if r["arm"] == arm] for arm in arms}

    def trial_weighted(arm, epochs):
        values = [(run_hours(r, epochs), r["trials"]) for r in planned[arm]]
        return sum(h * n for h, n in values) / sum(n for _, n in values), max(h for h, _ in values)

    stages = {"screen": [0.0, 0.0], "full": [0.0, 0.0], "seeds": [0.0, 0.0]}
    longest = {"screen": 0.0, "full": 0.0, "seeds": 0.0}
    for arm in arms:
        screen = sum(run_hours(r, args.screen_epochs) * r["trials"] for r in planned[arm])
        stages["screen"][0] += screen
        stages["screen"][1] += screen
        mean, worst = trial_weighted(arm, args.epochs)
        stages["full"][0] += args.keep * mean
        stages["full"][1] += args.keep * worst
        runs = args.seeds - 1 + (args.seeds if arm == "deviator" else 0)  # + the ablation, at Deviator's time
        stages["seeds"][0] += runs * mean
        stages["seeds"][1] += runs * worst
        longest["screen"] = max(longest["screen"], max(run_hours(r, args.screen_epochs) for r in planned[arm]))
        longest["full"] = longest["seeds"] = max(longest["full"], worst)
    suggested = {stage: f"{min(48, math.ceil(hours * 1.25 + 0.25)):02d}:00:00" for stage, hours in longest.items()}
    return stages, longest, suggested


def report(records, args, out):
    print("\nconfiguration          trials  nodes  step s  val s  peak GiB  run h (screen/full)  status")
    for r in records:
        if r["status"] != "ok":
            print(f"{r['label']:<22} {r['trials']:>6}  {'':>5}  {'':>6}  {'':>5}  {'':>8}  {'':>19}  {r['status']}")
            continue
        print(f"{r['label']:<22} {r['trials']:>6}  {r['nodes_per_run']:>5}  {r['train_step_s']:>6.3f}  "
              f"{r['val_batch_s']:>5.3f}  {r['peak_gib'] if r['peak_gib'] is not None else '-':>8}  "
              f"{run_hours(r, args.screen_epochs):>8.2f} / {run_hours(r, args.epochs):>7.2f}  ok")
    if not any(r["status"] == "ok" for r in records):
        return
    stages, longest, suggested = estimate(records, args)
    total = [sum(values[i] for values in stages.values()) for i in (0, 1)]
    print(f"\nSweep estimate ({args.trials} trials per arm x {args.screen_epochs} epochs, best {args.keep} x "
          f"{args.epochs} epochs, {args.seeds} seeds + ablation; charge {args.charge}/GPU-hour):")
    for stage, (typical, worst) in stages.items():
        print(f"  {stage:<7} {typical:7.1f} GPU-h typical, {worst:7.1f} worst | longest run {longest[stage]:5.1f} h "
              f"-> sbatch --time={suggested[stage]}")
    print(f"  total   {total[0]:7.1f} GPU-h typical ({total[0] * args.charge:.0f} units), {total[1]:7.1f} worst "
          f"({total[1] * args.charge:.0f} units)")
    if "deviator" not in {r["arm"] for r in records if r["status"] == "ok"}:
        print("  (no Deviator measurement: the ablation is not counted)")
    print(f"Measurements: {out}")


def main(argv=None):
    args, trainer_args = parse_args(argv)
    if args.trainer == "hood":
        import train_hood as module
    else:
        import train_benchmark as module
    configs = configurations(args)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out or REPOSITORY / "runs" / "timing" / f"{platform.node()}_{args.trainer}_{stamp}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    run_root = out.with_suffix("")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or "cpu"
    print(f"{len(configs)} configurations on {gpu} ({platform.machine()}) | PyTorch {torch.__version__} | "
          f"trainer {args.trainer} {' '.join(trainer_args)}", flush=True)
    data_cache = DataCache(module, args.trainer)
    patches = data_cache.patches()
    for patch in patches:
        patch.start()
    records = []
    try:
        for config in configs:
            record = time_configuration(config, args, trainer_args, module, data_cache, run_root)
            record.update(gpu=gpu, machine=platform.machine(), host=platform.node(), trainer=args.trainer,
                          trainer_args=trainer_args)
            records.append(record)
            with out.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
            print(f"{record['label']}: {record['status']} | step {record.get('train_step_s', float('nan')):.3f} s | "
                  f"val batch {record.get('val_batch_s', float('nan')):.3f} s | peak {record.get('peak_gib')} GiB | "
                  f"startup {record['startup_s']} s", flush=True)
    finally:
        for patch in patches:
            patch.stop()
        if not args.keep_runs:
            shutil.rmtree(run_root, ignore_errors=True)
    report(records, args, out)
    return records


if __name__ == "__main__":
    main()
