"""Local-edit benchmark data: bundle, loader, splits, kNN on the device, metrics, a training smoke run."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from benchmark_data import (
    BASE_DESIGN_ID, BenchmarkBundle, base_reference, benchmark_splits, build_bundle, load_benchmark_data, load_point,
)
from benchmark_metrics import nearest_design_curves, sibling_sweeps, split_scores
from mesh_neighborhood import device_neighbors, geometric_neighbors

# A toy B3 campaign: a 9 x 4 node section (y >= 0: the source acts on y = 0). Each edit moves three
# neighbouring top nodes, so the detector sees a three-node change on each side (its smallest region).
X, Y = np.meshgrid(np.arange(9.0), np.arange(4.0))
BASE_XYZ = np.c_[X.ravel(), Y.ravel()]
ELEMENTS = np.array([[9 * r + c + 1, 9 * r + c + 2, 9 * (r + 1) + c + 2, 9 * (r + 1) + c + 1]
                     for r in range(3) for c in range(8)])
TOP = 27  # row of the top-left node


def bump(first, dy):
    """Top nodes first..first + 2 moved by dy."""
    return {TOP + first + k: (0.0, dy) for k in range(3)}


# design: (split, positions, {moved row: displacement}, sibling member or None)
DESIGNS = {
    "base": ("base", [10.0, 20.0, 35.0], {}, None),
    "train_00000": ("train", [10.0, 20.0], bump(1, 0.6), None),
    "train_00001": ("train", [10.0, 20.0], bump(4, -0.5), None),
    "val_00000": ("val", [10.0, 20.0], bump(2, 0.4), None),
    "test_00000": ("test", [10.0, 35.0], bump(1, 0.7), None),
    **{f"sib_000_{k}": ("siblings", [10.0], bump(3, 0.2 * k), k) for k in range(1, 6)},
}
UNFINISHED, INVALID = "train_00001_p020", "train_00000_p020"


def stem(design, position):
    return f"{design}_p{int(position):03d}"


def toy_curve(design, position):
    moved = sum(dy for _, dy in DESIGNS[design][2].values())
    return (np.linspace(0.0, 1.0, 101) * (10.0 + position / 10.0) * (1.0 + 0.05 * moved)).astype(np.float32)


def write_campaign(root):
    root, folder = Path(root), Path(root) / "B3_heatsink"
    rows, records, curves = [], [], {"stem": [], "y": [], "valid": [], "status": []}
    for index, (design, (split, positions, moves, member)) in enumerate(DESIGNS.items()):
        xyz = BASE_XYZ.copy()
        for row, d in moves.items():
            xyz[row] += d
        ids = np.arange(1, len(xyz) + 1)
        moved = np.array(sorted(moves), dtype=int)
        (folder / design).mkdir(parents=True)
        np.savez_compressed(folder / design / f"{design}_mesh.npz", node_ids=ids, xyz=xyz, elements=ELEMENTS,
                            element_type="DC2D4", change_node_ids=ids[moved], change_base_xyz=BASE_XYZ[moved],
                            change_displacement=xyz[moved] - BASE_XYZ[moved])
        record = {"design": design, "split": split, "index": index, "positions": positions,
                  "params": {"moves": {str(k): v for k, v in moves.items()}}, "edit": design,
                  "n_features": int(bool(moves)), "quality": 1.0}
        if member:
            record["sibling"] = {"anchor": 0, "member": member, "level": 0.2 * member - 0.1, "size_coordinate": 3}
        records.append(record)
        for p in positions:
            rows.append({"order": len(rows), "benchmark": "B3", "folder": "B3_heatsink", "split": split,
                         "design": design, "position": p, "stem": stem(design, p), "fields": "float32",
                         "nodes": len(BASE_XYZ)})
            if stem(design, p) != UNFINISHED:
                curves["stem"].append(stem(design, p))
                curves["y"].append(toy_curve(design, p))
                curves["valid"].append(stem(design, p) != INVALID)
                curves["status"].append("completed" if stem(design, p) != INVALID else "aborted")
    (folder / "designs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    with open(root / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "qa").mkdir()
    np.savez_compressed(root / "qa" / "curves_B3.npz", stem=np.array(curves["stem"]), y=np.stack(curves["y"]),
                        valid=np.array(curves["valid"]), status=np.array(curves["status"]))
    return root


class BenchmarkDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = write_campaign(cls.tmp.name)
        cls.path = build_bundle(cls.root, "B3", refresh_curves=False, workers=1)
        cls.bundle = BenchmarkBundle(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_bundle_holds_meshes_tokens_and_finished_runs(self):
        b = self.bundle
        self.assertEqual(list(b.design), list(DESIGNS))
        self.assertEqual(len(b.run_design), sum(len(v[1]) for v in DESIGNS.values()) - 1)  # one unfinished
        self.assertEqual(int((~b.run_valid).sum()), 1)
        d = list(DESIGNS).index("train_00001")
        mesh = b.mesh(d)
        self.assertEqual(mesh.shape, (len(BASE_XYZ), 3))
        self.assertTrue(np.all(mesh[:, 2] == 0))
        np.testing.assert_allclose(mesh[TOP + 4, :2], BASE_XYZ[TOP + 4] + (0.0, -0.5))
        # Detected tokens, no node IDs: the three dented base nodes and the three new ones.
        change, moved = b.changes(d), [TOP + 4, TOP + 5, TOP + 6]
        base_side, own = change["side"] == 0, change["side"] == 1
        np.testing.assert_array_equal(change["rows"][own], moved)
        self.assertTrue((change["rows"][base_side] == -1).all())
        np.testing.assert_allclose(change["static"][own, :3] + change["static"][own, 3:], mesh[moved], atol=1e-6)
        np.testing.assert_allclose(change["static"][base_side, :2], BASE_XYZ[moved])
        self.assertTrue((change["static"][:, 4] < 0).all())  # every offset points into the dent
        self.assertEqual(len(b.changes(BASE_DESIGN_ID)["rows"]), 0)
        self.assertEqual(b.meta["designs_without_tokens"], [])

    def test_sample_numbers_positions_and_load_points(self):
        b = self.bundle
        self.assertEqual(b.position_count, 11)  # 9 family positions + 2 unseen test positions
        sample = b.sample_number(4, b.positions.index(35.0))
        self.assertEqual((b.sample_design(sample), b.sample_position(sample)), (4, 35.0))
        self.assertTrue(b.unseen_position(sample))
        self.assertFalse(b.unseen_position(b.sample_number(4, 0)))
        np.testing.assert_array_equal(load_point("B3", 35.0), [35.0, 0.0])
        np.testing.assert_array_equal(load_point("B4", 50.0), [50.0, 20.0])
        np.testing.assert_array_equal(load_point("B1", None), [0.0, 0.0])

    def test_loader_and_splits(self):
        b = self.bundle
        data = load_benchmark_data(b)
        self.assertNotIn(BASE_DESIGN_ID, data["design_ids"])
        self.assertNotIn(INVALID, data["source_runs"])
        splits = benchmark_splits(b, data)
        self.assertEqual(set(splits), {"train", "validation", "test", "siblings"})
        self.assertEqual(len(splits["train"]["run_numbers"]), 2)  # 4 train runs: 1 unfinished, 1 invalid
        self.assertEqual(splits["siblings"]["design_ids"], [5, 6, 7, 8, 9])
        self.assertIs(data["mesh_geometries"][0], b.mesh(int(data["design_ids"][0])))
        self.assertEqual(sorted(base_reference(b)), [10.0, 20.0, 35.0])
        with_base = benchmark_splits(b, load_benchmark_data(b, include_base=True))
        self.assertIn(BASE_DESIGN_ID, with_base["train"]["design_ids"])


class DeviceNeighborsTest(unittest.TestCase):
    def test_same_graph_as_kdtree(self):
        points = torch.from_numpy(np.random.default_rng(0).normal(size=(500, 3)) * [50, 20, 0.0])
        expected = geometric_neighbors(points, 16).numpy()
        got = device_neighbors(points, 16, chunk_size=128).numpy()
        self.assertEqual(got.shape, expected.shape)
        np.testing.assert_array_equal(got[:, 0], np.arange(500))  # every node is its own nearest
        self.assertTrue(all(set(a) == set(b) for a, b in zip(got, expected)))


class BenchmarkMetricsTest(unittest.TestCase):
    def test_effect_scores(self):
        x = np.linspace(0, 1, 11)
        base = np.tile(10 * x + 1, (4, 1))
        true = base * np.array([[1.1], [0.9], [1.2], [1.0]])
        perfect = split_scores(true, true, base)
        self.assertAlmostEqual(perfect["effect"]["effect_r2"], 1.0)
        self.assertAlmostEqual(perfect["effect"]["headline_effect_slope"], 1.0)
        self.assertLessEqual(perfect["baselines"]["copy_base"]["effect_r2"], 0.0)
        half = split_scores(true, base + 0.5 * (true - base), base)
        self.assertAlmostEqual(half["effect"]["headline_effect_slope"], 0.5)

    def test_sibling_sweeps_flags_collapsed_predictions(self):
        base = np.ones((5, 3))
        true = base * (1 + 0.1 * np.arange(5))[:, None]
        good = sibling_sweeps(["a"] * 5, [1, 2, 3, 4, 5], true, true, base)
        self.assertEqual(good["sweeps"], 1)
        self.assertAlmostEqual(good["mean_rank_correlation"], 1.0)
        self.assertAlmostEqual(good["median_range_ratio"], 1.0)
        flat = sibling_sweeps(["a"] * 5, [1, 2, 3, 4, 5], true, np.tile(true[2], (5, 1)), base)
        self.assertEqual((flat["flat_predicted_sweeps"], flat["median_range_ratio"]), (1, 0.0))

    def test_nearest_design_needs_a_run_at_the_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = BenchmarkBundle(build_bundle(write_campaign(tmp), "B3", refresh_curves=False, workers=1))
            test = list(DESIGNS).index("test_00000")
            p10, p35 = bundle.positions.index(10.0), bundle.positions.index(35.0)
            curves = nearest_design_curves(bundle, [1, 2], [(test, p10), (test, p35)])
        # train_00000 (top nodes 1-3 up 0.6) is nearest to test (the same nodes up 0.7); no train design at 35 mm.
        np.testing.assert_allclose(curves[0], toy_curve("train_00000", 10.0))
        self.assertTrue(np.isnan(curves[1]).all())


class TrainingSmokeTest(unittest.TestCase):
    def test_trains_and_scores_every_split(self):
        from train_benchmark_history import main
        with tempfile.TemporaryDirectory() as tmp:
            path = build_bundle(write_campaign(Path(tmp) / "campaign"), "B3", refresh_curves=False, workers=1)
            out = Path(tmp) / "run"
            results = main(["--bundle", str(path), "--device", "cpu", "--epochs", "1", "--batch-size", "2",
                            "--width", "16", "--num-heads", "2", "--num-latents", "4", "--latent-layers", "1",
                            "--temporal-layers", "1", "--neighborhood-layers", "1", "--neighborhood-k", "4",
                            "--wandb-mode", "disabled", "--output-dir", str(out)])
            metrics = json.loads((out / "benchmark_metrics.json").read_text())
            with np.load(out / "predictions.npz") as predictions:
                shape, runs = predictions["y_pred"].shape, len(predictions["run_number"])
            self.assertEqual(set(results), {"best", "last_checkpoint/"})
            self.assertEqual(set(metrics), {"train", "validation", "test", "siblings"})
            self.assertIn("unseen_positions", metrics["test"])
            self.assertEqual(metrics["siblings"]["sibling_sweeps"]["sweeps"], 1)
            self.assertEqual(shape, (runs, 101))
            self.assertTrue((out / "last_checkpoint" / "benchmark_metrics.json").is_file())
            # Step 1 of the model: the bundle's tokens came from the same detector, so they were used as found.
            config = json.loads((out / "config.json").read_text())
            self.assertTrue(config["design_change"]["registration"]["tokens"].startswith("cached"))
            from deviator import DETECTOR_FILE, DesignChangeDetector
            self.assertEqual(DesignChangeDetector.load(out / DETECTOR_FILE).signature,
                             BenchmarkBundle(path).detector_signature)

    def test_a_baseline_trains_without_the_change_path(self):
        from baseline_models import GRAPH_FILE
        from deviator import DETECTOR_FILE, TABLE_FILE
        from train_benchmark_history import main
        with tempfile.TemporaryDirectory() as tmp:
            path = build_bundle(write_campaign(Path(tmp) / "campaign"), "B3", refresh_curves=False, workers=1)
            out = Path(tmp) / "run"
            options = {"processor_size": 2, "hidden_dim_processor": 8, "hidden_dim_node_encoder": 8,
                       "hidden_dim_edge_encoder": 8, "hidden_dim_node_decoder": 8}
            main(["--bundle", str(path), "--device", "cpu", "--epochs", "1", "--batch-size", "2", "--width", "16",
                  "--num-heads", "2", "--num-latents", "4", "--latent-layers", "1", "--temporal-layers", "1",
                  "--model", "meshgraphnet", "--model-options", json.dumps(options),
                  "--wandb-mode", "disabled", "--output-dir", str(out)])
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["architecture"]["name"], "MeshGraphNet")
            self.assertNotIn("design_change", config)
            self.assertFalse((out / TABLE_FILE).exists() or (out / DETECTOR_FILE).exists())
            self.assertTrue((out / GRAPH_FILE).is_file())
            self.assertTrue((out / "benchmark_metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
