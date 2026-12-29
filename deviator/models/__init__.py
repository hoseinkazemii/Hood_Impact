"""Deviator (this work) and the literature baselines, behind one constructor.

    build_model("deviator", kwargs)       Deviator (deviator.py)
    build_model("transolver", kwargs)     SharedNetwork(node_encoder="transolver"), no change path
    build_model("geotransolver", kwargs)  idem, GeoTransolver's node encoder
    build_model("meshgraphnet", kwargs)   idem, MeshGraphNet's node encoder

The command-line options of every trainer come from MODEL_DEFAULTS: the shared network's
options (all models), Deviator's own options (its node encoder and change path, refused for
a baseline), ``--model-options`` (a baseline's PhysicsNeMo options as JSON) and
``--base-geometry`` (the side experiment, refused for Deviator).
"""
from __future__ import annotations

from ..utils import explicit_options, parse_bool, parse_json_object
from .baselines import BASELINE_MODELS, BASELINE_NAMES, resolve_baseline_options
from .deviator import Deviator
from .network import SharedNetwork

MODELS = ("deviator", *BASELINE_MODELS)
MODEL_NAMES = {"deviator": "Deviator", **BASELINE_NAMES}
# config.json format of a run; runs of other versions are not read.
CONFIG_VERSION = 3
# The shared network, the same for every model: load-conditioned pooling, latent mixing, time decoder.
SHARED_DEFAULTS = {
    "width": 128,
    "num_heads": 4,
    "num_latents": 256,
    "latent_layers": 3,
    "temporal_layers": 2,
    "dropout": 0.1,
    "fourier_num_frequencies": 6,
    "fourier_min_frequency_hz": 20.0,
    "fourier_max_frequency_hz": 640.0,
}
# Deviator only: its node encoder (attention over each node's neighborhood_k nearest
# neighbours; chunk size bounds memory, not the result) and its change path (False: the ablation).
DEVIATOR_DEFAULTS = {
    "neighborhood_layers": 2,
    "neighborhood_k": 256,
    "neighborhood_chunk_size": 1024,
    "change_path": True,
}
# base_geometry (baselines only, a side experiment, off in the main comparison): the node encoder also
# reads each node's displacement from the base design.
MODEL_DEFAULTS = {"model": "deviator", "model_options": {}, "base_geometry": False, **SHARED_DEFAULTS,
                  **DEVIATOR_DEFAULTS}


def build_model(model, kwargs):
    """Deviator, or a baseline: the shared network with the baseline's node encoder and no change path."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}; got {model!r}")
    return Deviator(**kwargs) if model == "deviator" else SharedNetwork(**kwargs)


def model_title(model, kwargs):
    """The model's name for logs and reports."""
    name = MODEL_NAMES[model]
    if kwargs.get("base_geometry"):
        return f"{name} + base geometry (side experiment)"
    return name if kwargs.get("change_path", True) else f"{name} without its change path (ablation)"


def add_model_arguments(parser, defaults=MODEL_DEFAULTS):
    """One command-line option per entry of ``defaults``."""
    for key, default in defaults.items():
        option = f"--{key.replace('_', '-')}"
        if key == "model":
            parser.add_argument(option, choices=MODELS, default=default,
                                help="deviator (this work) or a literature baseline")
        elif key == "model_options":
            parser.add_argument(option, type=parse_json_object, default=dict(default), metavar="JSON",
                                help="a baseline's options, PhysicsNeMo's names, e.g. '{\"n_layers\": 4}'")
        elif isinstance(default, bool):
            parser.add_argument(option, type=parse_bool, default=default, metavar="{true,false}")
        else:
            parser.add_argument(option, type=type(default), default=default)


def apply_model_arguments(args, parser, argv):
    """Check the options against --model and resolve a baseline's --model-options (PhysicsNeMo defaults filled in)."""
    if args.model == "deviator":
        if args.model_options:
            parser.error("--model-options sets a baseline's options; Deviator's are its own flags")
        if args.base_geometry:
            parser.error("--base-geometry is a baseline's extra input; Deviator compares a design with the base "
                         "design in its change path")
        return
    given = sorted(option for option in explicit_options(argv) if option[2:].replace("-", "_") in DEVIATOR_DEFAULTS)
    if given:
        parser.error(f"{', '.join(given)}: Deviator's own options (its node encoder and change path); "
                     f"--model {args.model} has neither")
    try:
        args.model_options = resolve_baseline_options(args.model, args.model_options)
    except ValueError as error:
        parser.error(str(error))


def model_kwargs(args):
    """Constructor kwargs of ``args.model``: the shared network's options, then Deviator's own or the baseline's."""
    shared = {key: getattr(args, key) for key in SHARED_DEFAULTS}
    if args.model == "deviator":
        return {**shared, **{key: getattr(args, key) for key in DEVIATOR_DEFAULTS}}
    return {**shared, "node_encoder": args.model, "node_encoder_options": dict(args.model_options),
            "base_geometry": args.base_geometry}


def model_arguments(model, kwargs):
    """The settings (MODEL_DEFAULTS keys) that rebuild constructor ``kwargs`` of ``model``."""
    kwargs = dict(kwargs)
    options = {}
    if model != "deviator":
        kwargs.pop("node_encoder")
        options = kwargs.pop("node_encoder_options")
    return {"model": model, "model_options": options, **kwargs}


def architecture_config(model, kwargs):
    """The "architecture" entry of a run's config.json."""
    return {"name": MODEL_NAMES[model], "model": model, "kwargs": kwargs}


def saved_model(config):
    """(model, constructor kwargs) of a run's config.json."""
    if config.get("format_version") != CONFIG_VERSION:
        raise ValueError(f"config.json format_version {config.get('format_version')!r}; this code reads "
                         f"version {CONFIG_VERSION} runs only")
    architecture = config["architecture"]
    model, kwargs = architecture["model"], dict(architecture["kwargs"])
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r} in config.json")
    if model != "deviator" and kwargs.get("node_encoder") != model:
        raise ValueError(f"A saved {model} run must have node_encoder={model!r}; got {kwargs.get('node_encoder')!r}")
    return model, kwargs
