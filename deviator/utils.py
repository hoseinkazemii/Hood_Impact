"""Small helpers shared by the entry scripts: strict JSON, command-line parsing, logging, W&B."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

# api.wandb.ai can answer slower than W&B's 90 s default on a cluster; online starts get a
# longer timeout and retries, then fail before the data load.
WANDB_INIT_ATTEMPTS = 3
WANDB_INIT_TIMEOUT_SECONDS = 300
WANDB_RETRY_DELAY_SECONDS = 60
WANDB_MODES = ("disabled", "offline", "online")
# One project for every run of the paper (hood and benchmarks, every model), so they compare side by side.
WANDB_PROJECT = "deviator"


def clean_json(value):
    """JSON-ready copy of ``value``: numpy scalars to Python, non-finite floats to None."""
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path, payload):
    """Strict JSON (an undefined R2 is null)."""
    Path(path).write_text(json.dumps(clean_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_bool(text):
    """'true'/'false' (also 1/0, yes/no) for switches given as values, as the launchers pass them."""
    value = str(text).strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false; got {text!r}")


def parse_json_object(text):
    """A JSON object given on the command line, e.g. '{"n_layers": 2, "slice_num": 64}'."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"not valid JSON: {error}") from None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return value


def explicit_options(argv):
    """The --options written on the command line (not their defaults)."""
    return {token.split("=", 1)[0] for token in argv if token.startswith("--")}


def add_wandb_arguments(parser):
    parser.add_argument("--wandb-mode", choices=WANDB_MODES, default=os.environ.get("WANDB_MODE") or "online",
                        help="Tracking mode; defaults to WANDB_MODE, or online when unset.")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT") or WANDB_PROJECT,
                        help=f"Defaults to the WANDB_PROJECT variable, or {WANDB_PROJECT} when unset.")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY") or None,
                        help="W&B team/account; defaults to WANDB_ENTITY or your default team.")
    parser.add_argument("--run-name")


def check_wandb_mode(parser, args):
    # argparse does not check a default (here from WANDB_MODE) against choices.
    if args.wandb_mode not in WANDB_MODES:
        parser.error("WANDB_MODE must be disabled, offline, or online; override it with --wandb-mode")


def start_logging(name, output_dir):
    """A logger writing to output_dir/training.log and stdout; close it with stop_logging."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (logging.FileHandler(Path(output_dir) / "training.log", encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
    return logger


def stop_logging(logger):
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def initialize_wandb(args, initial_config, output_dir, logger):
    """Start W&B before the data load and save where the run went (wandb_run.json)."""
    import wandb

    run = None
    try:
        logger.info("Initializing W&B: mode=%s | project=%s | entity=%s",
                    args.wandb_mode, args.wandb_project, args.wandb_entity or "default team")
        attempts = WANDB_INIT_ATTEMPTS if args.wandb_mode == "online" else 1
        for attempt in range(1, attempts + 1):
            try:
                run = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                                 name=args.run_name or Path(output_dir).name, config=initial_config,
                                 dir=str(output_dir), mode=args.wandb_mode,
                                 settings=wandb.Settings(init_timeout=WANDB_INIT_TIMEOUT_SECONDS))
                break
            except Exception as exc:
                if attempt == attempts:
                    raise
                logger.warning("W&B initialization attempt %s/%s failed (%s); retrying in %s s",
                               attempt, attempts, exc, WANDB_RETRY_DELAY_SECONDS)
                time.sleep(WANDB_RETRY_DELAY_SECONDS)
        run.define_metric("epoch")
        for metric in ("train/loss", "val/loss", "val/mae", "lr"):
            run.define_metric(metric, step_metric="epoch")
        mode = run.settings.mode
        metadata = {"id": run.id, "name": run.name, "project": run.project, "entity": run.entity, "mode": mode,
                    "url": run.url if mode == "online" else None}
        write_json(Path(output_dir) / "wandb_run.json", metadata)
        logger.info("W&B run: mode=%s | project=%s | entity=%s | id=%s | URL=%s",
                    mode, run.project, run.entity, run.id, metadata["url"] or "none (local tracking)")
        if mode != args.wandb_mode:
            raise RuntimeError(f"Requested W&B mode {args.wandb_mode!r}, but initialized {mode!r}")
        return run
    except Exception as exc:
        message = (f"W&B initialization failed (mode={args.wandb_mode}, project={args.wandb_project}, "
                   f"entity={args.wandb_entity or 'default team'}). For online logging run `python -m wandb login` "
                   "in the training environment (on the cluster login node before submission) and check the "
                   "team/project and the network; --wandb-mode offline logs locally, --wandb-mode disabled "
                   "turns tracking off.")
        logger.error("%s Cause: %s", message, exc)
        if run is not None:
            run.finish(exit_code=1)
        raise RuntimeError(message) from exc
