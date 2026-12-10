"""Local-edit benchmark dataset (B1 plate, B3 heat sink, B4 beam) for Deviator and the baselines.

The benchmark campaign (benchmarks/local_edit/campaign.py, run on Delta) writes, under its data
root, per benchmark folder: designs.jsonl, <design>/<design>_mesh.npz (the design's mesh and edit
tokens) and one <stem>_results.npz per run, and qa/curves_<B>.npz (campaign_report.py: every
finished run's main curve on 101 points). Training reads one file per benchmark, built once:

    python benchmark_data.py bundle --root /projects/bbqg/$USER/LocalEditBenchmarks --benchmark B4

writes <root>/training/B4_bundle.npz: every design's mesh (float32), its edit tokens, and every
finished run's curve, load point, design and split. Rebuild it to add runs finished since.
Bundles before version 3 (2026-12-07) are refused: version 1 held the generator's node-ID tokens,
version 2 tokens without the detector's signature.

Model inputs, the same kinds as for the hood (geometry and load position only):
  mesh    the design's nodes in mm, (N, 3): the 2D section's x, y and z = 0. Every design of a
          benchmark is the one base mesh with nodes moved (no re-meshing), so rows match.
  load    the load point in the mesh frame, (2,) mm: B3 the source centre on the bottom face
          (x, 0), B4 the pad centre on the top face (x, 20). B1 has one load case: (0, 0).
  tokens  the edit, found by Deviator's own first step (deviator.DesignChangeDetector,
          the base mesh as the reference) from the base and the design's meshes alone (no node IDs;
          the generator's change_* lists are not read): every changed boundary node of either
          design, as an anchor on the base and the offset to the design ("edit" tokens; z = 0).
          The bundle keeps them as a cache with the detector's signature; the trainer uses them
          only if its own detector has the same signature (else it detects them again).
Target: the run's main curve (campaign.curve): B1 grip force (kN) vs elongation 0-1.5 mm, B3
mean source temperature rise (K) vs time 0-600 s, B4 pad force (kN) vs pad deflection 0-2 mm, on
101 points, given against progress = x / x_end in [0, 1] (the model's "time" input; the Fourier
time features then span 0.5-16 cycles over a curve, as the hood's 20-640 Hz over 25 ms).

The base design (design ID 0) is solved at every load position; its curves are the reference the
edit effects are measured from (never a network input) and, by default, not trained on.
Sample numbers: P * design_id + position_index + 1, P = the benchmark's load positions (with the
unseen test positions; B1: 1), so a run's design is (sample - 1) // P.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAMPAIGN_DIR = HERE / "benchmarks" / "local_edit"
BUNDLE_VERSION = 3  # 2: detected tokens instead of node-ID tokens; 3: the model's detector, with its signature
BASE_DESIGN, BASE_DESIGN_ID = "base", 0
# Plan split -> trainer split. train/validation/test as for the hood; the rest are extra
# evaluation sets (never trained on, never used for model selection).
SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test", "ood_combo": "ood_combo",
               "ood_extent": "ood_extent", "siblings": "siblings"}
EVALUATION_SPLITS = ("validation", "test", "ood_combo", "ood_extent", "siblings")
# y of the face the load acts on, in the base mesh (checked against it when bundling).
LOAD_FACE = {"B3": ("min", 0.0), "B4": ("max", 20.0)}
CHANGE_TOLERANCE_MM = 1e-9


def campaign_modules():
    """campaign and campaign_report from benchmarks/local_edit (they import their siblings)."""
    if str(CAMPAIGN_DIR) not in sys.path:
        sys.path.insert(0, str(CAMPAIGN_DIR))
    import campaign
    import campaign_report
    return campaign, campaign_report


def load_point(key, position):
    """(2,) load point in mm in the mesh frame of benchmark ``key`` at ``position`` (mm or None)."""
    if key not in LOAD_FACE:
        return np.zeros(2, np.float32)
    return np.array([float(position), LOAD_FACE[key][1]], np.float32)


# ---- bundle ----------------------------------------------------------------------------------------
def model_mesh(xyz):
    """(N, 3) float32 mesh as the model reads it: the 2D section's x, y and z = 0."""
    mesh = np.zeros((len(xyz), 3), np.float32)
    mesh[:, :2] = np.asarray(xyz, np.float32)[:, :2]
    return mesh


def change_detector(base_xyz, elements):
    """The model's change-node detector for a benchmark: the base mesh (as the model reads it) and
    its 1-based elements; the same call in the bundle and in the trainer gives the same signature."""
    from deviator import DesignChangeDetector

    return DesignChangeDetector(model_mesh(base_xyz), np.asarray(elements, np.int64) - 1, kind="auto")


def build_bundle(root, key, out=None, refresh_curves=True, workers=8):
    """Pack benchmark ``key`` of the campaign at ``root`` into one npz; returns its path."""
    C, R = campaign_modules()
    root = Path(root)
    cfg = C.BENCHMARKS[key]
    folder = root / cfg["folder"]
    out = Path(out) if out else root / "training" / f"{key}_bundle.npz"
    started = time.time()
    with open(root / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["benchmark"] == key]
    if refresh_curves:
        # Incremental: only runs finished since the last report are read.
        table = R.curves(root, key, rows, R.load_runs(root, rows), root / "qa")
        stems = {stem: (entry[2], bool(entry[4]), entry[1]["status"]) for stem, entry in table.items()}
    else:
        with np.load(root / "qa" / f"curves_{key}.npz", allow_pickle=False) as c:
            stems = {str(s): (c["y"][i], bool(c["valid"][i]), str(c["status"][i])) for i, s in enumerate(c["stem"])}
    records = [json.loads(line) for line in (folder / "designs.jsonl").read_text().splitlines() if line.strip()]
    if records[0]["design"] != BASE_DESIGN:
        raise ValueError(f"{folder / 'designs.jsonl'}: the first design must be the base")
    names = [r["design"] for r in records]
    family = C.family(key)
    positions = [p for p in family.POSITIONS] + list(getattr(family, "TEST_POSITIONS", []))
    position_index = {None if p is None else float(p): i for i, p in enumerate(positions)}

    base = np.load(folder / BASE_DESIGN / f"{BASE_DESIGN}_mesh.npz")
    node_ids, base_xyz = base["node_ids"], base["xyz"].astype(np.float32)
    if not np.array_equal(node_ids, np.arange(1, len(node_ids) + 1)):
        raise ValueError("The base mesh's node IDs must be 1..N in row order")
    if key in LOAD_FACE:
        side, y = LOAD_FACE[key]
        face = base_xyz[:, 1].min() if side == "min" else base_xyz[:, 1].max()
        if abs(face - y) > 1e-6:
            raise ValueError(f"{key}: the load face is at y = {face}, expected {y}")
    xyz = np.empty((len(records), *base_xyz.shape), np.float32)
    for d, r in enumerate(records):
        with np.load(folder / r["design"] / f"{r['design']}_mesh.npz", allow_pickle=False) as mesh:
            if not np.array_equal(mesh["node_ids"], node_ids):
                raise ValueError(f"{r['design']}: node IDs differ from the base mesh")
            xyz[d] = mesh["xyz"].astype(np.float32)
    # Step 1 of the model, with its own detector (the trainer checks the signature).
    detector = change_detector(base_xyz, base["elements"])
    cells = detector.cells
    found = detector.detect_many(((model_mesh(xyz[d]), cells) for d in range(len(records))), workers,
                                 progress=lambda n: print(f"  {n}/{len(records)} designs: tokens detected",
                                                          flush=True))
    rows_of, side_of, static_of, counts, untokened = [], [], [], [], []
    for d, tokens in enumerate(found):
        if d == BASE_DESIGN_ID and len(tokens["rows"]):
            raise ValueError("The detector finds a change between the base mesh and itself")
        if d != BASE_DESIGN_ID and not len(tokens["rows"]):
            untokened.append(records[d]["design"])
        own = tokens["rows"] >= 0  # edited-side tokens are nodes of the design's own mesh
        error = np.abs(tokens["static"][own, :2] + tokens["static"][own, 3:5] - xyz[d][tokens["rows"][own]]).max(
            initial=0)
        if error > 1e-3:
            raise ValueError(f"{records[d]['design']}: detected tokens do not match the mesh ({error:.3g} mm)")
        rows_of.append(tokens["rows"].astype(np.int32))
        side_of.append(tokens["side"].astype(np.int8))
        static_of.append(tokens["static"].astype(np.float32))
        counts.append(len(tokens["rows"]))
    if untokened:
        print(f"  {len(untokened)} edited designs have no detected change (first: {untokened[:5]}); "
              "they train as the base geometry", flush=True)

    design_id = {name: d for d, name in enumerate(names)}
    run_design, run_position, run_stem, run_y, run_valid, run_status = [], [], [], [], [], []
    for r in rows:  # the manifest's order
        if r["stem"] not in stems:
            continue  # not finished yet
        y, ok, status = stems[r["stem"]]
        run_design.append(design_id[r["design"]])
        run_position.append(float(r["position"]) if r["position"] else np.nan)
        run_stem.append(r["stem"])
        run_y.append(np.asarray(y, np.float32))
        run_valid.append(ok)
        run_status.append(status)
    order = np.lexsort((np.array(run_position), np.array(run_design))) if run_design else np.zeros(0, int)
    run_design, run_position = np.array(run_design, np.int64)[order], np.array(run_position, np.float64)[order]
    run_stem, run_status = np.array(run_stem)[order], np.array(run_status)[order]
    run_y = [run_y[i] for i in order]
    run_valid = np.array(run_valid, bool)[order]
    pindex = np.array([position_index[None if np.isnan(p) else p] for p in run_position], np.int64)
    meta = {
        "bundle_version": BUNDLE_VERSION, "benchmark": key, "folder": cfg["folder"], "root": str(root),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "x_end": C.END[key],
        "x_label": {"B1": "elongation (mm)", "B3": "time (s)", "B4": "pad deflection (mm)"}[key],
        "y_label": {"B1": "grip force (kN)", "B3": "source temperature rise (K)", "B4": "pad force (kN)"}[key],
        "headline": C.HEADLINE[key], "positions": positions,
        "test_positions": list(getattr(family, "TEST_POSITIONS", [])),
        "load_point": ("(0, 0): one load case" if key not in LOAD_FACE else
                       f"(position, {LOAD_FACE[key][1]}): the load face y in the mesh frame"),
        "designs": len(records), "runs": len(run_design), "valid_runs": int(np.sum(run_valid)),
        "tokens": "deviator.DesignChangeDetector (Deviator's step 1) against the base (no node IDs)",
        "detector": detector.describe(),
        "tokens_per_design_median": float(np.median(counts[1:])) if len(counts) > 1 else 0.0,
        "designs_without_tokens": untokened,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part.npz")
    np.savez(
        partial, meta=np.array(json.dumps(meta)), node_ids=node_ids, base_xyz=base_xyz,
        elements=base["elements"].astype(np.int32), element_type=base["element_type"],
        design=np.array(names), design_split=np.array([r["split"] for r in records]),
        design_record=np.array([json.dumps({k: r[k] for k in ("params", "edit", "positions", "sibling", "index",
                                                                 "n_features", "quality") if k in r})
                                for r in records]),
        xyz=xyz, token_offsets=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        token_rows=np.concatenate(rows_of), token_side=np.concatenate(side_of),
        token_static=np.concatenate(static_of),
        run_design=run_design, run_position=run_position, run_position_index=pindex,
        run_stem=run_stem, run_status=run_status, run_valid=run_valid,
        run_y=np.stack(run_y) if run_y else np.zeros((0, R.GRID), np.float32),
        x=np.linspace(0.0, C.END[key], R.GRID),
    )
    partial.replace(out)
    print(f"{key}: {len(records)} designs, {len(run_design)} finished runs ({int(np.sum(run_valid))} valid) "
          f"-> {out} ({out.stat().st_size / 1e9:.2f} GB, {time.time() - started:.0f} s)", flush=True)
    return out


# ---- loading ---------------------------------------------------------------------------------------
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
    """The trainer's data dict (as local_edits_data.load_local_edit_data) of the valid runs.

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
    return {
        "mesh_geometries": [bundle.mesh(int(d)) for d in designs],
        "indentor_positions": np.stack([load_point(bundle.key, None if np.isnan(p) else p)
                                        for p in bundle.run_position[index]]) if len(index) else np.zeros((0, 2), np.float32),
        "time_arrays": [bundle.progress] * len(index),
        "accelerations": [bundle.run_y[i] for i in index],
        "run_numbers": [bundle.sample_number(d, p) for d, p in zip(designs, bundle.run_position_index[index])],
        "source_runs": [str(bundle.run_stem[i]) for i in index],
        "design_ids": designs.astype(np.int64),
    }


def benchmark_splits(bundle: BenchmarkBundle, data):
    """{split: {"design_ids", "run_numbers"}} from the plan's split of each design.

    train, validation and test as the hood trainer's splits (the base design, when loaded, is a
    training design); ood_combo, ood_extent and siblings are extra evaluation sets.
    """
    out = {name: {"design_ids": set(), "run_numbers": []} for name in ("train", *EVALUATION_SPLITS)}
    for design, run in zip(data["design_ids"], data["run_numbers"]):
        split = bundle.split_of(int(design))
        name = "train" if split == BASE_DESIGN else split
        out[name]["design_ids"].add(int(design))
        out[name]["run_numbers"].append(int(run))
    for name in ("train", "validation", "test"):
        if not out[name]["run_numbers"]:
            raise ValueError(f"The {name} split has no finished valid run yet")
    return {name: {"design_ids": sorted(group["design_ids"]), "run_numbers": group["run_numbers"]}
            for name, group in out.items() if group["run_numbers"]}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bundle", help="pack one or more benchmarks of a campaign root")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--benchmark", nargs="+", choices=("B1", "B3", "B4"), default=["B1", "B3", "B4"])
    b.add_argument("--out-dir", type=Path, help="default <root>/training")
    b.add_argument("--no-refresh", action="store_true", help="use qa/curves_<B>.npz as it is")
    b.add_argument("--workers", type=int, default=8, help="processes detecting the edit tokens")
    s = sub.add_parser("summary", help="print a bundle's counts")
    s.add_argument("bundle", type=Path)
    args = parser.parse_args()
    if args.command == "bundle":
        for key in args.benchmark:
            build_bundle(args.root, key, out=(args.out_dir / f"{key}_bundle.npz") if args.out_dir else None,
                         refresh_curves=not args.no_refresh, workers=args.workers)
    else:
        bundle = BenchmarkBundle(args.bundle)
        print(bundle)
        data = load_benchmark_data(bundle)
        for name, group in benchmark_splits(bundle, data).items():
            print(f"  {name:<11} {len(group['design_ids']):>6} designs {len(group['run_numbers']):>7} runs")
        print("  base reference positions:", sorted(base_reference(bundle), key=lambda p: -1 if p is None else p))


if __name__ == "__main__":
    main()
