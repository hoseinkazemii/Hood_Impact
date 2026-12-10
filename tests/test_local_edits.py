"""Local-edit dataset: sample numbering, design-6 exclusion, meshes, change tables and metrics."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from local_edit_metrics import local_edit_report
from local_edits_data import (
    LocalEditGeometry, base_reference_curves, load_local_edit_data, sample_design, sample_location, sample_number,
)
from deviator import DesignChangeDetector, change_summary, register_design_changes
from train_mesh_impact_history import build_config, parse_args
from utils.utils import DataPreprocessor

from toy_local_edits import FIRST_LABEL, INNER_PANEL, block, deck_text

# Headform, a 6 x 6 inner-panel grid and outer skin, interleaved (tests/toy_local_edits.py).
DECK = deck_text()
TIMES = np.linspace(0.0, 0.007, 8)
# run, design, location; design 6 has 3 locations here, the edits 2 each.
RUNS = [(1, "D6", 1), (2, "D6", 2), (3, "D6", 3), (4, "N1", 1), (5, "N1", 2), (6, "N2", 1), (7, "N2", 2)]
CHANGES = {"N1": block(0, 0, 2.0), "N2": block(2, 2, 3.0)}  # 4 x 4 node blocks of the inner panel


def edited(design):
    mesh = INNER_PANEL.copy()
    for label, *_, dz in CHANGES[design]:
        mesh[label - FIRST_LABEL, 2] += dz
    return mesh


def curve(run):
    return 50.0 * np.sin(np.pi * TIMES / TIMES[-1]) * (1.0 + 0.1 * run) + run


def write_dataset(root):
    root = Path(root)
    (root / "inp_files").mkdir()
    (root / "output_history_acc").mkdir()
    (root / "design_changes").mkdir()
    (root / "inp_files" / "HoodImpact_1.inp").write_text(DECK)
    pd.DataFrame([{"run": run, "design": design, "location": location, "role": "near",
                   "x_mm": 0.5 + location, "y_mm": 0.5, "dist_to_edit_mm": 10.0 * location}
                  for run, design, location in RUNS]).to_csv(root / "manifest_local_edits.csv", index=False)
    for run, _, _ in RUNS:
        pd.DataFrame({"Time": TIMES, "A(in g)": curve(run)}).to_csv(
            root / "output_history_acc" / f"HoodImpact_{run}_SAE1000_interp1000.csv", index=False)
    for design, rows in CHANGES.items():
        pd.DataFrame(rows, columns=["label", "x", "y", "z_design6", "dz"]).to_csv(
            root / "design_changes" / f"{design}_changed_nodes.csv", index=False)
    # Both edits on one site, both shallower: N1 is N2's sibling.
    pd.DataFrame({"design": ["N1", "N2"], "kind": "single", "variant": "S", "dz_max_mm": [2.0, 3.0],
                  "dz_min_mm": [0.0, 0.0]}).to_csv(root / "local_edit_designs.csv", index=False)
    pd.DataFrame({"design": ["N1", "N2"], "site": ["s1", "s1"]}).to_csv(root / "local_edit_doe.csv", index=False)
    return root


def preprocessor_for(root, stride=1):
    config = SimpleNamespace(
        inp_dir=str(root / "inp_files"), impact_coords_path=str(root / "manifest_local_edits.csv"),
        acceleration_dir=str(root / "output_history_acc"), time_subsample_stride=stride, max_train_time=None)
    return DataPreprocessor(config)


class LocalEditDataTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = write_dataset(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_sample_numbers_put_one_location_in_one_slot(self):
        self.assertEqual(sample_number(54, 9), 54 * 142 + 9)
        self.assertEqual((sample_design(54 * 142 + 9), sample_location(54 * 142 + 9)), (54, 9))
        self.assertEqual((sample_design(142), sample_location(142)), (0, 142))
        with self.assertRaises(ValueError):
            sample_number(1, 143)

    def test_loader_skips_design_6_and_adds_dz(self):
        data = DataPreprocessor.load_all_data(preprocessor_for(self.root))
        self.assertEqual(data["run_numbers"], [143, 144, 285, 286])
        self.assertEqual(data["source_runs"], [4, 5, 6, 7])
        np.testing.assert_array_equal(data["mesh_geometries"][0], edited("N1"))
        np.testing.assert_array_equal(data["mesh_geometries"][2], edited("N2"))
        self.assertEqual(float(data["mesh_geometries"][2][14, 2]), 3.0)  # grid point (2, 2): node 34, row 14
        # One shared, read-only mesh per design.
        self.assertIs(data["mesh_geometries"][0], data["mesh_geometries"][1])
        self.assertFalse(data["mesh_geometries"][0].flags.writeable)
        np.testing.assert_allclose(data["indentor_positions"][1], [2.5, 0.5])
        np.testing.assert_allclose(data["accelerations"][3], curve(7), rtol=1e-6)

    def test_far_role_excluded_before_loading_curves(self):
        path = self.root / "manifest_local_edits.csv"
        manifest = pd.read_csv(path)
        manifest.loc[manifest.run == 4, "role"] = "far"
        manifest.loc[manifest.run == 6, "role"] = "twin"  # same location on another design
        manifest.to_csv(path, index=False)
        (self.root / "output_history_acc" / "HoodImpact_4_SAE1000_interp1000.csv").unlink()
        processor = preprocessor_for(self.root)
        self.assertEqual(processor.load_all_data()["source_runs"], [5, 6, 7])
        self.assertEqual(load_local_edit_data(processor, include_base=True)["source_runs"], [1, 2, 3, 5, 6, 7])

    def test_base_reference_and_include_base(self):
        processor = preprocessor_for(self.root, stride=2)
        curves, times = base_reference_curves(processor)
        self.assertEqual(sorted(curves), [1, 2, 3])
        np.testing.assert_allclose(times, TIMES[::2], rtol=1e-6)
        np.testing.assert_allclose(curves[2], curve(2)[::2], rtol=1e-6)
        data = load_local_edit_data(processor, include_base=True)
        self.assertEqual(data["run_numbers"][:3], [1, 2, 3])

    def test_change_tables_register_against_the_meshes(self):
        # Step 1 of the model: its detector, with design 6's inner panel as the reference, finds every design's
        # change nodes while registering the loaded runs.
        geometry, _, _ = LocalEditGeometry.from_manifest(self.root / "manifest_local_edits.csv", self.root / "inp_files")
        data = load_local_edit_data(preprocessor_for(self.root))
        model = SimpleNamespace(design_changes=None,
                                change_detector=DesignChangeDetector(geometry.base_xyz, geometry.faces, kind="shell"))
        changes, summary = register_design_changes(model, data["mesh_geometries"],
                                                   [sample_design(s) for s in data["run_numbers"]], lambda mesh: mesh,
                                                   geometry.cells)
        report = change_summary(changes, lambda d: f"N{d}")
        # Detected without node IDs: the 16 lifted design-6 nodes and the 16 lifted N2 nodes.
        change, lifted = changes[2], sorted(label - FIRST_LABEL for label, *_ in CHANGES["N2"])
        base_side, own = change["side"] == 0, change["side"] == 1
        np.testing.assert_array_equal(change["rows"][own], lifted)
        self.assertTrue((change["rows"][base_side] == -1).all())
        np.testing.assert_allclose(change["static"][base_side, :3], INNER_PANEL[lifted])
        np.testing.assert_allclose(change["static"][own, :3] + change["static"][own, 3:], edited("N2")[lifted],
                                   atol=1e-5)
        self.assertTrue((change["static"][:, 5] > 0).all())  # every offset points up, as the edit
        self.assertEqual((report["N2"]["reference_side"], report["N2"]["design_side"]), (16, 16))
        self.assertEqual(summary["registered_meshes"], 2)
        self.assertTrue(summary["tokens"].startswith("detected"))
        self.assertEqual(model.design_changes.lookup(np.asarray(data["mesh_geometries"][2])), 1)

    def test_change_table_must_match_the_base_deck(self):
        pd.DataFrame([(21, 1.0, 0.0, 0.5, 2.0)], columns=["label", "x", "y", "z_design6", "dz"]).to_csv(
            self.root / "design_changes" / "N1_changed_nodes.csv", index=False)
        geometry, _, _ = LocalEditGeometry.from_manifest(self.root / "manifest_local_edits.csv",
                                                         self.root / "inp_files")
        with self.assertRaisesRegex(ValueError, "not design 6"):
            geometry.mesh(1)

    def test_report_scores_effects_against_design_6(self):
        processor = preprocessor_for(self.root)
        data = load_local_edit_data(processor)
        curves, times = base_reference_curves(processor)

        def split(indices, predictions):
            dataset = SimpleNamespace(run_numbers=[data["run_numbers"][i] for i in indices],
                                      time_arrays=[data["time_arrays"][i] for i in indices])
            truth = np.concatenate([data["accelerations"][i] for i in indices])
            return dataset, np.concatenate(predictions), truth

        n2_truth = [data["accelerations"][i] for i in (2, 3)]
        n2_base = [curves[1], curves[2]]
        cases = {"perfect": (n2_truth, 1.0), "copy_d6": (n2_base, 0.0)}
        for label, (prediction, expected) in cases.items():
            with self.subTest(label):
                report, runs, _ = local_edit_report({
                    "train": split((0, 1), [data["accelerations"][0], data["accelerations"][1]]),
                    "validation": split((2,), prediction[:1]),
                    "test": split((2, 3), prediction),
                }, curves, times, self.root / "manifest_local_edits.csv")
                test = report["splits"]["test"]
                self.assertAlmostEqual(test["difference_r2"], expected, places=6)
                # Sibling copy = design 6 + N1's true effect at the same location.
                effect_n1 = [data["accelerations"][i] - curves[i + 1] for i in (0, 1)]
                effect_n2 = [n2_truth[i] - n2_base[i] for i in (0, 1)]
                manual = 1 - sum(np.square(a - b).sum() for a, b in zip(effect_n1, effect_n2)) / sum(
                    np.square(b).sum() for b in effect_n2)
                self.assertAlmostEqual(test["baselines"]["sibling_copy"]["difference_r2"], manual, places=5)
                self.assertEqual(test["baselines"]["sibling_copy"]["runs"], 2)
                self.assertEqual(len(test["windows_difference_r2"]), 3)
                self.assertEqual(sorted(runs["split"].unique()), ["test", "train", "validation"])


class GlobalPoolingTest(unittest.TestCase):
    def test_all_global_tokens_and_mesh_derived_neighborhood_scale(self):
        import torch
        from mesh_impact_history import MeshImpactHistoryNet, saved_model_kwargs
        torch.manual_seed(0)
        model = MeshImpactHistoryNet(width=16, num_heads=2, num_latents=4, latent_layers=1, temporal_layers=1,
                                     neighborhood_layers=1, neighborhood_k=4, neighborhood_scale_mm=0.0,
                                     local_latents=0)
        self.assertEqual((model.num_global_latents, model.local_log_precision), (4, None))
        mesh = torch.randn(30, 3)
        out = model(mesh, torch.zeros(30, dtype=torch.long), torch.zeros(1, 2), torch.linspace(-1, 1, 5),
                    torch.zeros(5, dtype=torch.long), batch_size=1)
        out.square().mean().backward()
        self.assertTrue(torch.isfinite(out).all())
        # Configs saved before 2026-11-22 have neither key: half the tokens local, 20 mm offsets.
        old = MeshImpactHistoryNet(**saved_model_kwargs({"impact_conditioning": "film", "time_encoding": "fourier",
                                                         "pooling_query_residual": False,
                                                         "pool_impactor_nodes": False}, format_version=1),
                                   num_latents=4, width=16, num_heads=2)
        self.assertEqual((old.local_latents, old.neighborhood_scale_mm), (2, 20.0))


class LocalEditConfigTest(unittest.TestCase):
    def test_defaults_are_the_local_edit_dataset_and_launcher_model(self):
        from train_mesh_impact_history import MODEL_DEFAULTS
        with tempfile.TemporaryDirectory() as directory:
            base = ["--device", "cpu", "--output-dir", directory, "--wandb-mode", "disabled"]
            args = parse_args(base)
            config = build_config(args)
            self.assertTrue(config.impact_coords_path.endswith("HoodImpact_LocalEdits/manifest_local_edits.csv"))
            self.assertEqual((args.test_designs, args.val_designs), ([54], [55]))
            self.assertEqual({key: getattr(args, key) for key in MODEL_DEFAULTS}, MODEL_DEFAULTS)
            self.assertEqual(args.design_change_features, "edit")
            with self.assertRaises(SystemExit):
                parse_args(base + ["--design-change-features", "impact_relative"])
            with self.assertRaises(SystemExit):
                parse_args(base + ["--data-format", "euroncap1704"])


if __name__ == "__main__":
    unittest.main()
