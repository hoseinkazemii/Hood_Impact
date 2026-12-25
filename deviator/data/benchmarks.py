"""The local-edit benchmarks B1 (plate), B3 (heat sink) and B4 (beam), read from their training bundles.

data_generation/benchmarks builds the designs, solves them on Delta and packs each benchmark
into one bundle (data_generation/benchmarks/bundle.py):

    python data_generation/benchmarks/bundle.py --root $DATA --benchmark B4

writes <root>/training/B4_bundle.npz: every design's mesh, its edit tokens (a cache), and
every finished run's curve, load point, design and split.

Inputs and target, the same kinds as for the hood (geometry and load location only):
  mesh      the design's nodes in mm, (N, 3): the 2D section's x, y and z = 0. Every design
            of a benchmark is the one base mesh with nodes moved, so rows match.
  load      the load point in the mesh frame, (2,) mm: B3 the source centre on the bottom
            face (x, 0), B4 the pad centre on the top face (x, 20); B1 has one load case, (0, 0).
  tokens    the edit, found by Deviator's own first step (DesignChangeDetector, the base mesh
            as the reference) from the meshes alone; the bundle keeps them with the
            detector's signature, and a trainer uses them only if its detector has the same
            signature (else it detects them again).
  response  the run's main curve on 101 points: B1 grip force (kN) vs elongation 0-1.5 mm,
            B3 mean source temperature rise (K) vs time 0-600 s, B4 pad force (kN) vs pad
            deflection 0-2 mm, given against progress = x / x_end in [0, 1] (the model's
            "time" input).

The base design (design ID 0) is solved at every load position; its curves are the
reference the edit effects are measured from (never a network input) and, by default, not
trained on. Sample numbers: P * design_id + position_index + 1, P = the benchmark's load
positions (with the unseen test positions; B1: 1), so a run's design is (sample - 1) // P.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BUNDLE_VERSION = 3  # 3: tokens found by the model's own detector, with its signature
BENCHMARKS = ("B1", "B3", "B4")
BASE_DESIGN, BASE_DESIGN_ID = "base", 0
# Plan split -> trainer split. train/validation/test as for the hood; the rest are extra
# evaluation sets (never trained on, never used for model selection).
SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test", "ood_combo": "ood_combo",
               "ood_extent": "ood_extent", "siblings": "siblings"}
EVALUATION_SPLITS = ("validation", "test", "ood_combo", "ood_extent", "siblings")
# y of the face the load acts on, in the base mesh.
LOAD_FACE = {"B3": ("min", 0.0), "B4": ("max", 20.0)}


def load_point(key, position):
    """(2,) load point in mm in the mesh frame of benchmark ``key`` at ``position`` (mm or None)."""
    if key not in LOAD_FACE:
        return np.zeros(2, np.float32)
    return np.array([float(position), LOAD_FACE[key][1]], np.float32)


def model_mesh(xyz):
    """(N, 3) float32 mesh as the model reads it: the 2D section's x, y and z = 0."""
    mesh = np.zeros((len(xyz), 3), np.float32)
    mesh[:, :2] = np.asarray(xyz, np.float32)[:, :2]
    return mesh


def change_detector(base_xyz, elements):
    """The model's change-node detector for a benchmark: the base mesh (as the model reads it) and
    its 1-based elements; the same call in the bundle and in the trainer gives the same signature."""
    from ..models.change_detection import DesignChangeDetector

    return DesignChangeDetector(model_mesh(base_xyz), np.asarray(elements, np.int64) - 1, kind="auto")


class BenchmarkBundle:
    """One benchmark's bundle: meshes, edit tokens and run curves, as numpy arrays."""

    def __init__(self, path):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as z:
            self.meta = json.loads(str(z["meta"]))
            if self.meta.get("bundle_version") != BUNDLE_VERSION:
                raise ValueError(f"{path}: bundle version {self.meta.get('bundle_version')}, expected {BUNDLE_VERSION}")
            for name in ("node_ids", "base_xyz", "elements", "design", "design_split", "design_record", "xyz",
                         "token_offsets", "token_rows", "token_side", "token_static", "run_design",
                         "run_position", "run_position_index", "run_stem", "run_status", "run_valid", "run_y", "x"):
                setattr(self, name, z[name])
        self.key = self.meta["benchmark"]
        self.positions = self.meta["positions"]
        self.position_count = len(self.positions)
        self.x_end = float(self.meta["x_end"])
        self.progress = (self.x / self.x_end).astype(np.float32)
        self._meshes = {}
        if self.design[BASE_DESIGN_ID] != BASE_DESIGN:
            raise ValueError(f"{path}: design 0 must be the base")

    def __repr__(self):
        return (f"BenchmarkBundle({self.key}: {len(self.design)} designs, {len(self.run_design)} runs, "
                f"{int(self.run_valid.sum())} valid, {self.base_xyz.shape[0]} nodes)")

    def record(self, design):
        return json.loads(str(self.design_record[design]))

    def split_of(self, design):
        """Trainer split of design ID ``design``: train/validation/test/... or 'base'."""
        split = str(self.design_split[design])
        return BASE_DESIGN if split == BASE_DESIGN else SPLIT_NAMES[split]

    def mesh(self, design):
        """(N, 3) float32 mesh of design ``design`` (z = 0), shared by all its runs."""
        if design not in self._meshes:
            mesh = np.zeros((self.xyz.shape[1], 3), np.float32)
            mesh[:, :2] = self.xyz[design]
            mesh.setflags(write=False)
            self._meshes[design] = mesh
        return self._meshes[design]

    def cells(self):
        """The base mesh's elements as 0-based node rows (every design shares them)."""
        return self.elements.astype(np.int64) - 1

    @property
    def detector_signature(self):
        """Signature of the change-node detector that found the cached tokens."""
        return self.meta["detector"]["signature"]

    def changes(self, design):
        """Cached edit tokens of design ``design`` (the change record of DesignChangeDetector).

        static (M, 6): anchor x, y, z on the base and offset dx, dy, dz to the design (mm, z = 0);
        side: 0 a changed base node, 1 a changed node of the design; rows: the design's mesh row
        of a side-1 token, -1 for side 0.
        """
        lo, hi = self.token_offsets[design], self.token_offsets[design + 1]
        return {"rows": self.token_rows[lo:hi].astype(np.int64), "side": self.token_side[lo:hi].astype(np.int8),
                "static": self.token_static[lo:hi].astype(np.float32)}

    def sample_number(self, design, position_index):
        return self.position_count * int(design) + int(position_index) + 1

    def sample_design(self, sample):
        return (int(sample) - 1) // self.position_count

    def sample_position(self, sample):
        """Load position (mm) of a sample, or None (B1)."""
        return self.positions[(int(sample) - 1) % self.position_count]

    def unseen_position(self, sample):
        """True for a run at a load position no training design is solved at (B3 35/65, B4 50/150 mm)."""
        return self.sample_position(sample) in self.meta["test_positions"]


def load_benchmark_data(bundle: BenchmarkBundle, include_base=False, max_runs_per_split=None, seed=0):
    """The data dict (deviator.data.dataset) of the valid runs.

    Every valid run of every split; the base design's runs only with ``include_base`` (then as
    training runs). ``max_runs_per_split`` keeps a fixed random subset of each split (quick runs).
    """
    keep = bundle.run_valid.copy()
    if not include_base:
        keep &= bundle.run_design != BASE_DESIGN_ID
    index = np.flatnonzero(keep)
    if max_runs_per_split:
        rng = np.random.default_rng(seed)
        splits = np.array([bundle.split_of(d) for d in bundle.run_design[index]])
        chosen = []
        for split in np.unique(splits):
            members = index[splits == split]
            chosen.append(members if len(members) <= max_runs_per_split
                          else np.sort(rng.choice(members, max_runs_per_split, replace=False)))
        index = np.sort(np.concatenate(chosen))
    designs = bundle.run_design[index]
    loads = [load_point(bundle.key, None if np.isnan(p) else p) for p in bundle.run_position[index]]
    return {
        "meshes": [bundle.mesh(int(d)) for d in designs],
        "loads": np.stack(loads) if loads else np.zeros((0, 2), np.float32),
        "times": [bundle.progress] * len(index),
        "responses": [bundle.run_y[i] for i in index],
        "samples": [bundle.sample_number(d, p) for d, p in zip(designs, bundle.run_position_index[index])],
        "designs": designs.astype(np.int64).tolist(),
        "source_runs": [str(bundle.run_stem[i]) for i in index],
    }


def benchmark_splits(bundle: BenchmarkBundle, data):
    """{split: {"design_ids", "samples"}} from the plan's split of each design.

    train, validation and test as for the hood (the base design, when loaded, is a training
    design); ood_combo, ood_extent and siblings are extra evaluation sets.
    """
    out = {name: {"design_ids": set(), "samples": []} for name in ("train", *EVALUATION_SPLITS)}
    for design, sample in zip(data["designs"], data["samples"]):
        split = bundle.split_of(int(design))
        name = "train" if split == BASE_DESIGN else split
        out[name]["design_ids"].add(int(design))
        out[name]["samples"].append(int(sample))
    for name in ("train", "validation", "test"):
        if not out[name]["samples"]:
            raise ValueError(f"The {name} split has no finished valid run yet")
    return {name: {"design_ids": sorted(group["design_ids"]), "samples": group["samples"]}
            for name, group in out.items() if group["samples"]}


def base_reference(bundle: BenchmarkBundle):
    """{position (mm or None): base curve (101,)} of the valid base runs: the effects' reference."""
    out = {}
    for i in np.flatnonzero((bundle.run_design == BASE_DESIGN_ID) & bundle.run_valid):
        p = bundle.run_position[i]
        out[None if np.isnan(p) else float(p)] = bundle.run_y[i].astype(np.float64)
    return out


def design_changes(bundle: BenchmarkBundle, designs):
    """(signature, {design: change}): the bundle's cached tokens, for register_design_changes(cached=...)."""
    return bundle.detector_signature, {int(d): bundle.changes(int(d)) for d in designs}
