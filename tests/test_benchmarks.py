"""The B1/B3/B4 benchmarks: the bundle (data_generation/benchmarks/bundle.py), loader, splits, metrics,
and train_benchmark.py on a toy campaign."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from deviator.data.benchmarks import (
    BASE_DESIGN_ID, BenchmarkBundle, base_reference, benchmark_splits, load_benchmark_data, load_point,
)
from deviator.data.dataset import EpochSampler
from deviator.metrics.benchmarks import nearest_design_curves, sibling_sweeps, split_scores


def _bundle_module():
    path = Path(__file__).resolve().parents[1] / "data_generation" / "benchmarks" / "bundle.py"
    spec = importlib.util.spec_from_file_location("benchmark_bundle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_bundle = _bundle_module().build_bundle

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
        self.assertNotIn(BASE_DESIGN_ID, data["designs"])
        self.assertNotIn(INVALID, data["source_runs"])
        splits = benchmark_splits(b, data)
        self.assertEqual(set(splits), {"train", "validation", "test", "siblings"})
        self.assertEqual(len(splits["train"]["samples"]), 2)  # 4 train runs: 1 unfinished, 1 invalid
        self.assertEqual(splits["siblings"]["design_ids"], [5, 6, 7, 8, 9])
        self.assertIs(data["meshes"][0], b.mesh(int(data["designs"][0])))
        self.assertEqual(sorted(base_reference(b)), [10.0, 20.0, 35.0])
        with_base = benchmark_splits(b, load_benchmark_data(b, include_base=True))
        self.assertIn(BASE_DESIGN_ID, with_base["train"]["design_ids"])


class BenchmarkMetricsTest(unittest.TestCase):
    def test_effect_scores(self):
        x = np.linspace(0, 1, 11)
        base = np.tile(10 * x + 1, (4, 1))
        true = base * np.array([[1.1], [0.9], [1.2], [1.0]])
        perfect = split_scores(true, true, base)
        self.assertAlmostEqual(perfect["effect"]["effect_r2"], 1.0)
        self.assertAlmostEqual(perfect["effect"]["change_slope"], 1.0)
        copy = perfect["baselines"]["copy_base"]
        # Copying the base scores exactly 0, as for the hood (the same formula, scores.skill_r2).
        self.assertAlmostEqual(copy["effect"]["effect_r2"], 0.0)
        self.assertAlmostEqual(copy["effect"]["change_r2"], 0.0)
        half = split_scores(true, base + 0.5 * (true - base), base)
        self.assertAlmostEqual(half["effect"]["change_slope"], 0.5)
        self.assertAlmostEqual(perfect["curve"]["relative_l2"], 0.0)
        copy_l2 = np.mean(np.linalg.norm(base - true, axis=1) / np.linalg.norm(true, axis=1))
        self.assertAlmostEqual(copy["curve"]["relative_l2"], copy_l2)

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
        from deviator.models.change_detection import DETECTOR_FILE, DesignChangeDetector
        from train_benchmark import main
        with tempfile.TemporaryDirectory() as tmp:
            path = build_bundle(write_campaign(Path(tmp) / "campaign"), "B3", refresh_curves=False, workers=1)
            out = Path(tmp) / "run"
            results = main(["--bundle", str(path), "--device", "cpu", "--epochs", "1", "--batch-size", "2",
                            "--train-runs-per-epoch", "4", *SMALL_DEVIATOR, "--wandb-mode", "disabled",
                            "--output-dir", str(out)])
            metrics = json.loads((out / "benchmark_metrics.json").read_text())
            with np.load(out / "predictions.npz") as predictions:
                shape, runs = predictions["y_pred"].shape, len(predictions["sample"])
            self.assertEqual(set(results), {"best", "last"})
            self.assertEqual(set(metrics), {"train", "validation", "test", "siblings"})
            self.assertIn("unseen_positions", metrics["test"])
            self.assertEqual(metrics["siblings"]["sibling_sweeps"]["sweeps"], 1)
            self.assertEqual(shape, (runs, 101))
            self.assertTrue((out / "last_checkpoint" / "benchmark_metrics.json").is_file())
            # Step 1 of the model: the bundle's tokens came from the same detector, so they were used as found.
            config = json.loads((out / "config.json").read_text())
            self.assertTrue(config["design_change"]["registration"]["tokens"].startswith("cached"))
            self.assertEqual(DesignChangeDetector.load(out / DETECTOR_FILE).signature,
                             BenchmarkBundle(path).detector_signature)
            # The budget: 4 runs (2 batches) per epoch; the validation loss on the whole (2-run) split.
            self.assertEqual(config["training"]["train_runs_per_epoch"], 4)
            self.assertTrue(config["training"]["batch_sampling"].startswith("EpochSampler: 4 runs per epoch"))
            subset = json.loads((out / "validation_subset.json").read_text())
            self.assertEqual((subset["runs"], subset["of"]), (2, 2))

    def test_a_baseline_trains_without_the_change_path(self):
        from deviator.models.change_detection import DETECTOR_FILE
        from deviator.models.deviator import TABLE_FILE
        from deviator.models.meshgraphnet import GRAPH_FILE
        from train_benchmark import main
        with tempfile.TemporaryDirectory() as tmp:
            path = build_bundle(write_campaign(Path(tmp) / "campaign"), "B3", refresh_curves=False, workers=1)
            out = Path(tmp) / "run"
            options = {"processor_size": 2, "hidden_dim_processor": 8, "hidden_dim_node_encoder": 8,
                       "hidden_dim_edge_encoder": 8, "hidden_dim_node_decoder": 8}
            main(["--bundle", str(path), "--device", "cpu", "--epochs", "1", "--batch-size", "2", "--width", "16",
                  "--num-heads", "2", "--num-latents", "4", "--latent-layers", "1", "--temporal-layers", "1",
                  "--train-runs-per-epoch", "0", "--val-runs", "0",
                  "--model", "meshgraphnet", "--model-options", json.dumps(options),
                  "--wandb-mode", "disabled", "--output-dir", str(out)])
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["architecture"]["name"], "MeshGraphNet")
            self.assertNotIn("design_change", config)
            self.assertFalse((out / TABLE_FILE).exists() or (out / DETECTOR_FILE).exists())
            self.assertTrue((out / GRAPH_FILE).is_file())
            self.assertTrue((out / "benchmark_metrics.json").is_file())
            self.assertTrue(config["training"]["batch_sampling"].startswith("shuffle: one full pass"))


SMALL_DEVIATOR = ["--width", "16", "--num-heads", "2", "--num-latents", "4", "--latent-layers", "1",
                  "--temporal-layers", "1", "--neighborhood-layers", "1", "--neighborhood-k", "4"]


class BudgetTest(unittest.TestCase):
    def test_epoch_sampler_reads_a_stream_of_seeded_shuffles(self):
        sampler = EpochSampler(10, 4, seed=7)
        epochs = []
        for epoch in range(5):
            sampler.set_epoch(epoch)
            epochs.append(list(sampler))
        self.assertTrue(all(len(runs) == 4 == len(sampler) for runs in epochs))
        stream = sum(epochs, [])  # 20 positions = two whole shuffles, each run once per shuffle
        self.assertEqual((sorted(stream[:10]), sorted(stream[10:])), (list(range(10)), list(range(10))))
        self.assertNotEqual(stream[:10], stream[10:])
        # An epoch depends only on (seed, epoch): what a resumed run relies on.
        again = EpochSampler(10, 4, seed=7)
        again.set_epoch(3)
        self.assertEqual(list(again), epochs[3])
        other = EpochSampler(10, 4, seed=8)
        self.assertNotEqual(list(other), epochs[0])
        # More runs per epoch than the set holds: consecutive shuffles.
        small = EpochSampler(3, 7, seed=0)
        self.assertEqual(sorted(set(small)), [0, 1, 2])
        self.assertEqual(len(list(small)), 7)

    def test_validation_subset_is_fixed_and_sorted(self):
        from train_benchmark import validation_subset
        samples = list(range(100, 0, -1))
        chosen = validation_subset(samples, 10)
        self.assertEqual((len(chosen), chosen), (10, sorted(chosen)))
        self.assertTrue(set(chosen) <= set(samples))
        self.assertEqual(validation_subset(list(reversed(samples)), 10), chosen)  # no --seed, no order
        self.assertEqual(validation_subset(samples, 0), sorted(samples))
        self.assertEqual(validation_subset(samples, 500), sorted(samples))


class ResumeTest(unittest.TestCase):
    def test_a_baseline_with_the_base_geometry_resumes_exactly(self):
        from deviator.training import LAST_CHECKPOINT, Trainer
        from train_benchmark import main, parse_args
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = build_bundle(write_campaign(tmp / "campaign"), "B3", refresh_curves=False, workers=1)
            settings = ["--bundle", str(path), "--device", "cpu", "--epochs", "2", "--batch-size", "2", "--width", "16",
                        "--num-heads", "2", "--num-latents", "4", "--latent-layers", "1", "--temporal-layers", "1",
                        "--train-runs-per-epoch", "4", "--model", "transolver", "--model-options",
                        json.dumps({"n_layers": 1, "n_hidden": 16, "n_head": 2, "slice_num": 4}),
                        "--base-geometry", "true", "--wandb-mode", "disabled"]
            original = Trainer.save_checkpoint

            def save_then_stop(trainer, filename):
                original(trainer, filename)
                if Path(filename).name == LAST_CHECKPOINT and len(trainer.train_losses) == 1:
                    raise RuntimeError("simulated time limit")

            with mock.patch.object(Trainer, "save_checkpoint", save_then_stop):
                with self.assertRaisesRegex(RuntimeError, "simulated time limit"):
                    main([*settings, "--output-dir", str(tmp / "source")])
            with self.assertRaises(SystemExit):
                parse_args(["--resume-from", str(tmp / "source"), "--base-geometry", "false"])
            main(["--resume-from", str(tmp / "source"), "--output-dir", str(tmp / "resumed"), "--device", "cpu",
                  "--wandb-mode", "disabled"])
            main([*settings, "--output-dir", str(tmp / "baseline")])
            final, expected = (torch.load(tmp / name / LAST_CHECKPOINT, weights_only=True)
                               for name in ("resumed", "baseline"))
            self.assertEqual((final["train_losses"], final["val_losses"]),
                             (expected["train_losses"], expected["val_losses"]))
            configs = [json.loads((tmp / name / "config.json").read_text()) for name in ("resumed", "baseline")]
            # The toy's training edits move three nodes by 0.6 mm and three by 0.5 mm, in y.
            self.assertAlmostEqual(configs[0]["base_geometry"]["scale_mm"], np.sqrt((0.6 ** 2 + 0.5 ** 2) / 2), places=6)
            self.assertEqual(configs[0]["base_geometry"], configs[1]["base_geometry"])
            self.assertTrue((tmp / "resumed" / "benchmark_metrics.json").is_file())

    def test_a_stopped_run_resumes_exactly_and_a_finished_one_only_evaluates(self):
        from deviator.training import LAST_CHECKPOINT, Trainer
        from train_benchmark import main, parse_args
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = build_bundle(write_campaign(tmp / "campaign"), "B3", refresh_curves=False, workers=1)
            settings = ["--bundle", str(path), "--device", "cpu", "--epochs", "3", "--batch-size", "2",
                        "--train-runs-per-epoch", "3", "--val-runs", "1", "--dropout", "0.1", *SMALL_DEVIATOR,
                        "--wandb-mode", "disabled"]
            source, resumed, baseline, evaluated = (tmp / name for name in ("source", "resumed", "baseline",
                                                                            "evaluated"))
            original = Trainer.save_checkpoint

            def save_then_stop(trainer, filename):
                original(trainer, filename)
                if Path(filename).name == LAST_CHECKPOINT and len(trainer.train_losses) == 1:
                    raise RuntimeError("simulated time limit")

            with mock.patch.object(Trainer, "save_checkpoint", save_then_stop):
                with self.assertRaisesRegex(RuntimeError, "simulated time limit"):
                    main([*settings, "--output-dir", str(source)])
            for option, value in (("--epochs", "5"), ("--train-runs-per-epoch", "7"), ("--val-runs", "2"),
                                  ("--model", "transolver")):
                with self.subTest(option=option), self.assertRaises(SystemExit):
                    parse_args(["--resume-from", str(source), option, value])
            restart = ["--device", "cpu", "--wandb-mode", "disabled"]
            main(["--resume-from", str(source), "--output-dir", str(resumed), *restart])
            main([*settings, "--output-dir", str(baseline)])
            final = torch.load(resumed / LAST_CHECKPOINT, weights_only=True)
            expected = torch.load(baseline / LAST_CHECKPOINT, weights_only=True)
            self.assertEqual(len(final["train_losses"]), 3)
            self.assertEqual((final["train_losses"], final["val_losses"]),
                             (expected["train_losses"], expected["val_losses"]))
            for key, value in final["model_state_dict"].items():
                torch.testing.assert_close(value, expected["model_state_dict"][key], atol=0, rtol=0)
            config = json.loads((resumed / "config.json").read_text())
            self.assertEqual(config["training"]["resumed_after_epoch"], 1)
            self.assertEqual(config["data"]["bundle"], str(path.resolve()))
            self.assertEqual(json.loads((resumed / "validation_subset.json").read_text())["runs"], 1)
            # A run stopped after its last epoch (in the final evaluation) only evaluates.
            main(["--resume-from", str(resumed), "--output-dir", str(evaluated), *restart])
            history = json.loads((evaluated / "training_history.json").read_text())
            self.assertEqual(history["train_losses"], final["train_losses"])
            self.assertTrue((evaluated / "benchmark_metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
