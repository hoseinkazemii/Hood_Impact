"""The simple references on a benchmark's held-out splits, scored with the models' formulas
(deviator.metrics): what a learned surrogate has to beat. Writes references.json, which
`sweep.py report` puts beside the arms in ood_report.md.

    python scripts/benchmark_references.py --sweep /projects/bbqg/$USER/sweeps/b3_v1
    python scripts/benchmark_references.py --bundle .../B3_bundle.npz --output references_B3.json

References (none reads a curve of the design it predicts):
  copy_base       the base design's curve at the same load position (no effect: effect R2 = 0)
  nearest_design  the true curve of the training design with the nearest mesh, at the same load
                  position (the trainer's own baseline: nearest_design_curves)
  mean_curve      the mean training curve at the same load position (geometry-blind)
  ridge           ridge regression, one per load position, of the curve on the design's node
                  offsets from the base, reduced to their leading principal components over the
                  training designs (whitened); the component count and the penalty are chosen on
                  the validation split, as the models' configurations are

Splits and runs are the trainer's (benchmark_splits, every valid run). nearest_design,
mean_curve and ridge need training runs at the load position, so a split with runs at load
positions no training design is solved at (test of B3 and B4) is scored in two groups, as in
benchmark_metrics.json: <split>/seen_positions (every reference) and <split>/unseen_positions
(copy_base only). nearest_design and ridge read node coordinates by row, so they need every
design to keep the base mesh's node numbering (true here: the benchmarks only move nodes);
Deviator's change detector does not.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

import sweep  # noqa: E402
from deviator.data.benchmarks import (  # noqa: E402
    BASE_DESIGN_ID, EVALUATION_SPLITS, BenchmarkBundle, base_reference, benchmark_splits, load_benchmark_data,
)
from deviator.metrics.benchmarks import headline, nearest_design_curves, sibling_sweeps  # noqa: E402
from deviator.metrics.scores import score_runs  # noqa: E402

RIDGE_COMPONENTS = (4, 8, 16, 32, 64, 128, 256, 512)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def node_offsets(bundle, designs):
    """(designs, 2 x nodes) node offsets from the base mesh, float32."""
    designs = np.asarray(designs, np.int64)
    base = bundle.xyz[BASE_DESIGN_ID].reshape(-1).astype(np.float32)
    return bundle.xyz[designs].reshape(len(designs), -1).astype(np.float32) - base


class RidgeOnOffsets:
    """Ridge regression of the curve on whitened principal components of the node offsets, one
    regression per load position; fit on the training runs, sized on the validation runs."""

    def __init__(self, bundle, train_designs, train_runs):
        from sklearn.decomposition import PCA

        offsets = node_offsets(bundle, train_designs)
        self.components = int(min(max(RIDGE_COMPONENTS), len(train_designs) - 1, offsets.shape[1]))
        self.pca = PCA(n_components=self.components, whiten=True, random_state=0, copy=False)
        scores = self.pca.fit_transform(offsets).astype(np.float64)
        del offsets
        row_of = {int(d): i for i, d in enumerate(train_designs)}
        # Per load position: the centred normal equations, sliced to any leading component count.
        self.fits = {}
        for position, (designs, curves) in train_runs.items():
            x = scores[[row_of[d] for d in designs]]
            y = np.asarray(curves, np.float64)
            x_mean, y_mean = x.mean(0), y.mean(0)
            xc = x - x_mean
            self.fits[position] = (x_mean, y_mean, xc.T @ xc, xc.T @ (y - y_mean))
        self.chosen = None

    def features(self, bundle, designs):
        return self.pca.transform(node_offsets(bundle, designs)).astype(np.float64)

    def predict(self, features, positions, components=None, alpha=None):
        components, alpha = components or self.chosen[0], alpha or self.chosen[1]
        out = np.empty((len(positions), len(next(iter(self.fits.values()))[1])))
        for position in np.unique(positions):
            rows = np.flatnonzero(positions == position)
            x_mean, y_mean, gram, cross = self.fits[int(position)]
            c = min(components, len(x_mean))
            weights = np.linalg.solve(gram[:c, :c] + alpha * np.eye(c), cross[:c])
            out[rows] = y_mean + (features[rows, :c] - x_mean[:c]) @ weights
        return out

    def choose(self, features, positions, y_true):
        """The grid point with the lowest validation squared error; returns the whole grid."""
        grid = []
        for components in sorted({min(c, self.components) for c in RIDGE_COMPONENTS}):
            for alpha in RIDGE_ALPHAS:
                error = float(np.mean((self.predict(features, positions, components, alpha) - y_true) ** 2))
                grid.append({"components": components, "alpha": alpha, "validation_mse": error})
        best = min(grid, key=lambda g: g["validation_mse"])
        self.chosen = (best["components"], best["alpha"])
        return grid


def evaluation_groups(bundle, splits):
    """{group: samples} named as in benchmark_metrics.json: a split, or its seen_positions and
    unseen_positions when it has runs at both."""
    groups = {}
    for name in EVALUATION_SPLITS:
        if name not in splits:
            continue
        samples = np.asarray(splits[name]["samples"], np.int64)
        unseen = np.array([bundle.unseen_position(s) for s in samples])
        if unseen.any() and not unseen.all():
            groups[f"{name}/seen_positions"] = samples[~unseen]
            groups[f"{name}/unseen_positions"] = samples[unseen]
        else:
            groups[name] = samples
    return groups


def references(bundle):
    data = load_benchmark_data(bundle)
    splits = benchmark_splits(bundle, data)
    curve_of = dict(zip(data["samples"], data["responses"]))
    position_index = lambda samples: np.array([(int(s) - 1) % bundle.position_count for s in samples])  # noqa: E731
    designs_of = lambda samples: np.array([bundle.sample_design(s) for s in samples])  # noqa: E731
    reference = base_reference(bundle)

    train = np.asarray(splits["train"]["samples"], np.int64)
    train_designs = np.asarray(splits["train"]["design_ids"], np.int64)
    train_runs = {}
    for design, position, sample in zip(designs_of(train), position_index(train), train):
        designs, curves = train_runs.setdefault(int(position), ([], []))
        designs.append(int(design))
        curves.append(curve_of[int(sample)])
    print(f"{bundle}: {len(train)} training runs of {len(train_designs)} designs at {len(train_runs)} load positions")
    ridge = RidgeOnOffsets(bundle, train_designs, train_runs)

    groups, features = evaluation_groups(bundle, splits), {}
    for group, samples in groups.items():
        features[group] = ridge.features(bundle, designs_of(samples))
    validation = groups.get("validation")
    if validation is None:
        raise SystemExit("No validation split: the ridge needs it to choose its size")
    have = np.isin(position_index(validation), list(train_runs))
    grid = ridge.choose(features["validation"][have], position_index(validation)[have],
                        np.stack([curve_of[int(s)] for s in validation[have]]).astype(np.float64))
    print(f"ridge: {ridge.chosen[0]} components, alpha {ridge.chosen[1]:g} (lowest validation MSE of the grid)")

    out = {}
    for group, samples in groups.items():
        designs, positions = designs_of(samples), position_index(samples)
        have = np.isin(positions, list(train_runs))
        if have.any() and not have.all():
            print(f"  {group}: {int((~have).sum())} of {len(samples)} runs are at load positions with no training run; "
                  "every reference leaves them out")
        rows = have if have.any() else np.ones(len(samples), bool)
        y_true = np.stack([curve_of[int(s)] for s in samples[rows]]).astype(np.float64)
        base = np.stack([reference[bundle.sample_position(s)] for s in samples[rows]])
        curves = {"copy_base": base}
        if have.any():
            curves["nearest_design"] = nearest_design_curves(
                bundle, train_designs, list(zip(designs[rows], positions[rows])))
            curves["mean_curve"] = np.stack([ridge.fits[int(p)][1] for p in positions[rows]])
            curves["ridge"] = ridge.predict(features[group][rows], positions[rows])
        entries = {}
        for name, prediction in curves.items():
            entry = score_runs(y_true, prediction, base, headline)
            if group == "siblings":
                # One sweep = one sibling set at one load position (as train_benchmark.py).
                sibling = [bundle.record(int(d)).get("sibling", {}) for d in designs[rows]]
                sets = [f"{s.get('anchor')}@{bundle.sample_position(sample)}"
                        for s, sample in zip(sibling, samples[rows])]
                entry["sibling_sweeps"] = sibling_sweeps(sets, [s.get("member", 0) for s in sibling], y_true,
                                                         prediction, base)
            entries[name] = entry
        out[group] = {"runs": int(rows.sum()), "group_runs": len(samples), "references": entries}
    return {"benchmark": bundle.key, "bundle": str(Path(bundle.path).resolve()),
            "created": datetime.now().isoformat(timespec="seconds"), "commit": sweep.git_commit(),
            "train_runs": len(train),
            "ridge": {"components": ridge.chosen[0], "alpha": ridge.chosen[1], "pca_components": ridge.components,
                      "chosen_on": "validation MSE", "grid": grid},
            "groups": out}


def bundle_of(spec):
    """The --bundle of a benchmark sweep's trainer arguments."""
    if spec.get("trainer") != "benchmark":
        raise SystemExit(f"{spec.get('name')} is a {spec.get('trainer')} sweep; the references are for benchmarks")
    arguments = spec["trainer_args"]
    for i, token in enumerate(arguments):
        if token == "--bundle" and i + 1 < len(arguments):
            return arguments[i + 1]
        if token.startswith("--bundle="):
            return token.split("=", 1)[1]
    raise SystemExit("The sweep's trainer arguments hold no --bundle; pass --bundle")


def print_table(payload):
    for group, item in payload["groups"].items():
        print(f"{group} ({item['runs']} runs)")
        for name, entry in item["references"].items():
            line = (f"  {name:15s} effect R2 {entry['effect']['effect_r2']:7.3f} | relative L2 "
                    f"{entry['curve']['relative_l2']:.4f} | headline change MAE {entry['effect']['change_mae_pct_points']:.2f}")
            sweeps = entry.get("sibling_sweeps")
            if sweeps:
                line += (f" | rank correlation {sweeps['mean_rank_correlation']:.3f}, range ratio "
                         f"{sweeps['median_range_ratio']:.3f}")
            print(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", help="a benchmark sweep folder: its bundle, and the output folder")
    parser.add_argument("--bundle", help="the benchmark bundle (default: the sweep's)")
    parser.add_argument("--output", help=f"output JSON (default: <sweep>/{sweep.REFERENCES_FILE})")
    args = parser.parse_args(argv)
    if not (args.sweep or args.bundle):
        parser.error("give --sweep or --bundle")
    if not (args.sweep or args.output):
        parser.error("give --output (or --sweep)")
    bundle = args.bundle or bundle_of(sweep.read_json(Path(args.sweep) / sweep.SPEC_FILE))
    output = Path(args.output) if args.output else Path(args.sweep) / sweep.REFERENCES_FILE
    payload = references(BenchmarkBundle(bundle))
    sweep.write_json(output, payload)
    print_table(payload)
    print(f"Wrote {output}")
    return payload


if __name__ == "__main__":
    main()
