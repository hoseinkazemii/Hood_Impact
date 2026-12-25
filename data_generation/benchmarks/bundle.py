"""Pack one benchmark of the finished campaign into its training bundle.

    python data_generation/benchmarks/bundle.py --root /projects/bbqg/$USER/LocalEditBenchmarks --benchmark B4

The campaign (campaign.py, solve.py on Delta) writes under its data root, per benchmark
folder: designs.jsonl, <design>/<design>_mesh.npz and one <stem>_results.npz per run;
report.py keeps qa/curves_<B>.npz, every finished run's main curve on 101 points. This
script writes <root>/training/<B>_bundle.npz: every design's mesh (float32), its edit tokens,
and every finished run's curve, load point, design and split. Rebuild it to add runs
finished since. deviator.data.benchmarks reads it (the format is described there).

The edit tokens are found by Deviator's own first step (DesignChangeDetector, the base mesh
as the reference) from the meshes alone; the generator's node lists are not read. The bundle
keeps them as a cache with the detector's signature; the trainer uses them only if its own
detector has the same signature.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))  # the repository, for deviator

import campaign as C  # noqa: E402
import report as R  # noqa: E402
from deviator.data.benchmarks import (  # noqa: E402
    BASE_DESIGN, BASE_DESIGN_ID, BUNDLE_VERSION, LOAD_FACE, BenchmarkBundle, base_reference, benchmark_splits,
    change_detector, load_benchmark_data, model_mesh,
)


def build_bundle(root, key, out=None, refresh_curves=True, workers=8):
    """Pack benchmark ``key`` of the campaign at ``root`` into one npz; returns its path."""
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
            # Read each array once: indexing the npz itself re-reads the whole array for every run.
            y, valid, status = c["y"], c["valid"], c["status"]
            stems = {str(s): (y[i], bool(valid[i]), str(status[i])) for i, s in enumerate(c["stem"])}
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
        "tokens": "DesignChangeDetector (Deviator's step 1) against the base (no node IDs)",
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


def summarize(path):
    bundle = BenchmarkBundle(path)
    print(bundle)
    data = load_benchmark_data(bundle)
    for name, group in benchmark_splits(bundle, data).items():
        print(f"  {name:<11} {len(group['design_ids']):>6} designs {len(group['samples']):>7} runs")
    print("  base reference positions:", sorted(base_reference(bundle), key=lambda p: -1 if p is None else p))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="the campaign's data root")
    parser.add_argument("--benchmark", nargs="+", choices=tuple(C.BENCHMARKS), default=list(C.BENCHMARKS))
    parser.add_argument("--out-dir", type=Path, help="default <root>/training")
    parser.add_argument("--no-refresh", action="store_true", help="use qa/curves_<B>.npz as it is")
    parser.add_argument("--workers", type=int, default=8, help="processes detecting the edit tokens")
    args = parser.parse_args()
    for key in args.benchmark:
        path = build_bundle(args.root, key, out=(args.out_dir / f"{key}_bundle.npz") if args.out_dir else None,
                            refresh_curves=not args.no_refresh, workers=args.workers)
        summarize(path)


if __name__ == "__main__":
    main()
