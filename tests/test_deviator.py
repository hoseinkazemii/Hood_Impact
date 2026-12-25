"""Deviator (deviator.models.deviator): the change path, its edit tokens and table, and toy training.

The network reads geometry and the load location only. The reference design's simulated
curves are never an input; they are read after training, as the reference the edit effects
in local_edit_metrics.json are measured from.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deviator.data.hood import HoodGeometry, hood_splits
from deviator.inference import Predictor
from deviator.models.change_detection import DETECTOR_FILE, STATIC_CHANNELS, DesignChangeDetector
from deviator.models.deviator import TABLE_FILE, DesignChangeTable, Deviator, change_displacement_rms
from deviator.models.network import SharedNetwork
from toy_data import FIRST_LABEL, inner_label, training_args, write_dataset

KWARGS = dict(width=16, num_heads=2, num_latents=4, latent_layers=1, temporal_layers=2, dropout=0.0,
              neighborhood_layers=0)


def randomize_readouts(model, seed=3):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for readout in model.change_readouts:
            readout.output.weight.copy_(torch.randn(readout.output.weight.shape, generator=generator))


class ChangePathTests(unittest.TestCase):
    """Design 0 lists change nodes that did not move, design 1 moves three, design 2 has none."""

    def setUp(self):
        torch.manual_seed(5)
        self.meshes = [torch.randn(12, 3), torch.randn(12, 3), torch.randn(12, 3)]
        static = np.zeros((3, 4, len(STATIC_CHANNELS)), np.float32)
        static[:, :, :3] = np.random.default_rng(0).uniform(-200, 200, size=(3, 4, 3))
        static[1, :3, 3:6] = [[0.0, 0.0, 8.0], [3.0, -4.0, 0.0], [0.0, 0.0, -4.0]]
        self.table = DesignChangeTable([0, 1, 2], static, [4, 3, 0])
        for design, mesh in enumerate(self.meshes):
            self.table.register(mesh, design)
        self.load = torch.tensor([[0.2, -0.3], [0.2, -0.3], [-0.5, 0.4]])

    def model(self, cls=Deviator, **kwargs):
        torch.manual_seed(11)
        model = cls(**KWARGS, **kwargs).eval()
        model.set_scalers([10, -20, 5], [100, 50, 25], 0.0, 1.0)
        if model.change_path:
            model.design_changes = self.table
            model.set_change_displacement_scale(5.0)
        return model

    def predict(self, model, meshes=None, load=None):
        meshes = self.meshes if meshes is None else meshes
        mesh_batch = torch.cat([torch.full((len(mesh),), b) for b, mesh in enumerate(meshes)])
        time = torch.linspace(-1, 1, 6).repeat(len(meshes))
        time_batch = torch.arange(len(meshes)).repeat_interleave(6)
        return model(torch.cat(meshes), mesh_batch, self.load if load is None else load, time, time_batch,
                     batch_size=len(meshes))

    def test_starts_as_the_shared_network_with_identical_weights(self):
        shared, deviator = self.model(SharedNetwork), self.model()
        missing = deviator.load_state_dict(shared.state_dict(), strict=False).missing_keys
        self.assertTrue(missing and all(key.startswith("change_") for key in missing))
        torch.manual_seed(11)
        fresh = dict(Deviator(**KWARGS).named_parameters())
        for name, value in shared.named_parameters():
            torch.testing.assert_close(fresh[name], value, rtol=0, atol=0)
        # The readouts' output projections start at zero: the same prediction.
        torch.testing.assert_close(self.predict(deviator), self.predict(shared), rtol=0, atol=0)

    def test_ablation_is_the_shared_network(self):
        shared, ablation = self.model(SharedNetwork), self.model(change_path=False)
        self.assertEqual(set(ablation.state_dict()), set(shared.state_dict()))
        ablation.load_state_dict(shared.state_dict(), strict=True)
        torch.testing.assert_close(self.predict(ablation), self.predict(shared), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "no edit tokens"):
            ablation.set_change_displacement_scale(5.0)

    def test_tokens_are_normalized_anchor_and_scaled_offset(self):
        torch.manual_seed(11)
        model = Deviator(**KWARGS)
        model.set_scalers([10, -20, 5], [100, 50, 25], 0.0, 1.0)
        self.assertEqual(model.change_embedding[0].in_features, 6)
        static = torch.as_tensor(self.table.static[1:2])
        with self.assertRaisesRegex(RuntimeError, "displacement scale"):
            model.change_features(static)
        model.set_change_displacement_scale(5.0)
        features = model.change_features(static)
        torch.testing.assert_close(features[..., :3], (static[..., :3] - torch.tensor([10.0, -20, 5]))
                                   / torch.tensor([100.0, 50, 25]))
        torch.testing.assert_close(features[..., 3:], static[..., 3:6] / 5.0)

    def test_null_token_adds_nothing(self):
        # Only a design with change nodes moves once the readouts act: the null token's value is zero.
        shared, deviator = self.model(SharedNetwork), self.model()
        randomize_readouts(deviator)
        deviator.load_state_dict(shared.state_dict(), strict=False)
        difference = (self.predict(deviator) - self.predict(shared)).reshape(3, -1).abs().amax(dim=1)
        self.assertEqual(difference[2].item(), 0.0)
        self.assertGreater(difference[0].item(), 1e-3)
        self.assertGreater(difference[1].item(), 1e-3)

    def test_displacement_scale_is_the_rms_length_of_moved_nodes(self):
        changes = {design: {"static": self.table.static[design, :count]}
                   for design, count in enumerate(self.table.counts)}
        self.assertAlmostEqual(change_displacement_rms(changes, [0, 1, 2]), float(np.sqrt((64 + 25 + 16) / 3)))
        with self.assertRaisesRegex(ValueError, "move no change node"):
            change_displacement_rms(changes, [0, 2])

    def test_change_path_learns_from_the_response_loss(self):
        model = self.model().train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for step in range(2):
            optimizer.zero_grad()
            self.predict(model).square().mean().backward()
            if step == 0:
                self.assertGreater(model.change_readouts[0].output.weight.grad.abs().sum().item(), 0)
            optimizer.step()
        self.assertGreater(model.change_embedding[0].weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(self.predict(model)).all())

    def test_unknown_design_and_missing_table_are_errors(self):
        model = self.model()
        with self.assertRaisesRegex(KeyError, "not registered"):
            self.predict(model, meshes=[torch.randn(12, 3)], load=self.load[:1])
        model.design_changes = None
        with self.assertRaisesRegex(RuntimeError, "no design_changes table"):
            self.predict(model)

    def test_invalid_options_are_refused(self):
        with self.assertRaisesRegex(ValueError, "change_path"):
            Deviator(**KWARGS, change_path="yes")
        for key, value in (("node_encoder", "transolver"), ("node_encoder_options", {})):
            with self.assertRaisesRegex(ValueError, "baseline"):
                Deviator(**KWARGS, **{key: value})
        with self.assertRaises(TypeError):  # the removed reference-response input
            SharedNetwork(**KWARGS, reference_response=True)
        self.assertFalse(any("reference" in key for key in Deviator(**KWARGS).state_dict()))

    def test_table_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / TABLE_FILE
            self.table.save(path)
            loaded = DesignChangeTable.load(path)
        self.assertTrue(loaded.same_as(self.table))
        self.assertEqual(loaded.lookup(self.meshes[1]), 1)


def train(root, run_dir, *extra):
    from train_hood import main

    return main(training_args(root, run_dir, "--epochs", "1", "--dropout", "0", *extra))


class ToyTrainingTests(unittest.TestCase):
    def test_geometry_only_training_never_reads_the_base_response(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            predictions = []
            for gain in (1.0, 3.0):  # the same campaign except for design 6's simulated curves
                root = write_dataset(directory / f"data_{gain}", base_gain=gain)
                run_dir = directory / f"run_{gain}"
                train(root, run_dir)
                saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                self.assertFalse(any("reference" in key for key in saved["architecture"]["kwargs"]))
                # The RMS offset length of the training designs' (N1, N2) tokens, found by the run's saved detector.
                geometry, _, _ = HoodGeometry.from_manifest(root / "manifest_local_edits.csv", root / "inp_files")
                detector = DesignChangeDetector.load(run_dir / DETECTOR_FILE)
                changes = {d: detector.detect(geometry.mesh(d), geometry.cells(d)) for d in (1, 2)}
                self.assertAlmostEqual(saved["design_change"]["registration"]["edit_displacement_scale_mm"],
                                       change_displacement_rms(changes, [1, 2]), places=5)

                predictor = Predictor.from_run(run_dir)
                # 250 mm: an impact point no design was simulated at.
                run_predictions = np.stack([predictor.predict(geometry.mesh(4), [x, 0.5]) for x in (200.0, 250.0)])
                self.assertEqual(run_predictions.shape, (2, 8))
                self.assertTrue(np.isfinite(run_predictions).all())
                predictions.append(run_predictions)
            np.testing.assert_allclose(predictions[0], predictions[1], rtol=0, atol=1e-5)

    def test_training_on_the_base_design(self):
        from train_hood import parse_args

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            root, run_dir = write_dataset(directory / "data"), directory / "run"
            train(root, run_dir, "--epochs", "2", "--train-on-base-design", "true")

            samples = pd.read_csv(run_dir / "local_edit_samples.csv")
            base = samples[samples["design"] == "D6"]
            self.assertEqual(base["sample"].tolist(), [1, 2, 3])
            self.assertEqual(set(base["split"]), {"train"})
            splits = json.loads((run_dir / "splits.json").read_text(encoding="utf-8"))
            self.assertEqual(splits["train"]["design_ids"], [0, 1, 2])
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(config["data"]["train_on_base_design"])

            # Edit scores and baselines see edited designs only; design 6's fit is reported apart.
            report = json.loads((run_dir / "local_edit_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["splits"]["train"]["designs"], ["N1", "N2"])
            self.assertEqual(report["splits"]["train"]["runs"], 4)
            self.assertEqual(report["splits"]["train"]["base_design_fit"]["runs"], 3)
            self.assertNotIn("base_design_fit", report["splits"]["test"])
            self.assertNotIn("D6", set(pd.read_csv(run_dir / "local_edit_runs.csv")["design"]))
            table = DesignChangeTable.load(run_dir / TABLE_FILE)
            self.assertEqual(int(table.counts[list(table.designs).index(0)]), 0)

            # Geometry and load in, nothing else: design 6 and an edit predict from the saved run.
            predictor = Predictor.from_run(run_dir)
            geometry, _, _ = HoodGeometry.from_manifest(root / "manifest_local_edits.csv", root / "inp_files")
            for design in (0, 4):
                self.assertTrue(np.isfinite(predictor.predict(geometry.mesh(design), [150.0, 0.5])).all())
            # A hood the run never saw: the change-node detector compares it with design 6 on first use.
            unseen = geometry.mesh(0).copy()
            unseen[[inner_label(i, j) - FIRST_LABEL for i in range(1, 5) for j in range(1, 5)], 2] += 1.0
            with self.assertRaisesRegex(ValueError, "pass its cells"):
                predictor.predict(unseen, [150.0, 0.5])
            designs = len(predictor.model.design_changes.designs)
            self.assertTrue(np.isfinite(predictor.predict(unseen, [150.0, 0.5], cells=geometry.cells(0))).all())
            self.assertEqual(len(predictor.model.design_changes.designs), designs + 1)
            self.assertEqual(int(predictor.model.design_changes.counts[-1]), 32)

            # A resume keeps the option; design 6 can never be held out.
            resumed = parse_args(["--resume-from", str(run_dir), "--output-dir", str(directory / "resumed"),
                                  "--device", "cpu", "--wandb-mode", "disabled"])
            self.assertTrue(resumed.train_on_base_design)
            with self.assertRaisesRegex(ValueError, "cannot be held out"):
                hood_splits({"samples": [1, 143, 285], "designs": [0, 1, 2]}, [0], [1])


if __name__ == "__main__":
    unittest.main()
