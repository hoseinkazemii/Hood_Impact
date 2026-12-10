"""sweep.py: seeded equal-budget sampling, stage bookkeeping, and the whole protocol on the toy campaign."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sweep
from toy_local_edits import SHARED_TRAINING_ARGS, write_dataset


def toy_trainer_args(root):
    return ["--inp-dir", str(root / "inp_files"), "--impact-coords-path", str(root / "manifest_local_edits.csv"),
            "--acceleration-dir", str(root / "output_history_acc"), *SHARED_TRAINING_ARGS]


class SamplingTests(unittest.TestCase):
    def test_each_arm_has_its_own_seeded_stream_and_valid_flags(self):
        for arm in sweep.ARMS:
            first = [sweep.sample_configuration(np.random.default_rng(sweep.arm_seed(0, arm)), arm) for _ in range(5)]
            again = [sweep.sample_configuration(np.random.default_rng(sweep.arm_seed(0, arm)), arm) for _ in range(5)]
            self.assertEqual(first, again)
            for training, options in first:
                self.assertTrue(1e-4 <= training["lr"] <= 1e-3 and 1e-6 <= training["weight_decay"] <= 1e-3)
                if arm == "meshgraphnet":
                    self.assertEqual(len({options[key] for key in sweep.MGN_HIDDEN_KEYS}), 1)
                model, kwargs = sweep.parse_trainer("hood", sweep.trainer_flags(arm, training, options))
                self.assertEqual(model, arm)
                if arm == "deviator":
                    self.assertTrue(kwargs["change_path"])
                    self.assertFalse(kwargs["change_locality"])
                else:
                    self.assertEqual(kwargs["node_encoder"], arm)
                    self.assertFalse([key for key in kwargs if "change" in key or key.startswith("neighborhood")])
        self.assertNotEqual(sweep.arm_seed(0, "transolver"), sweep.arm_seed(0, "geotransolver"))
        # The ablation: Deviator's flags with the change path off.
        model, kwargs = sweep.parse_trainer("hood", sweep.trainer_flags(sweep.ABLATION, {"lr": 3e-4}, {}))
        self.assertEqual((model, kwargs["change_path"]), ("deviator", False))

    def test_slurm_array_ranges(self):
        self.assertEqual(sweep.compress([0, 1, 2, 5, 7, 8]), "0-2,5,7-8")
        self.assertEqual(sweep.compress([3]), "3")

    def test_plan_refuses_a_second_impact_path_and_options_it_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            for extra in (["--change-locality", "true"], ["--model", "transolver"], ["--seed", "1"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    sweep.main(["plan", "--sweep", str(Path(directory) / "s"), "--trainer", "hood", "--arms",
                                "deviator", "--trials", "1", "--", *SHARED_TRAINING_ARGS, *extra])


class ProtocolTests(unittest.TestCase):
    """plan -> screen -> promote -> full -> finalize -> seeds -> report, with the real trainer (subprocesses)."""

    def test_toy_sweep_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_dataset(Path(directory) / "data")
            folder = Path(directory) / "sweep"
            trainer = ["--", *toy_trainer_args(root), "--wandb-mode", "disabled"]
            sweep.main(["plan", "--sweep", str(folder), "--trainer", "hood", "--arms", "deviator", "meshgraphnet",
                        "--trials", "2", "--keep", "1", "--epochs", "2", "--screen-epochs", "1", "--seeds", "42", "43",
                        *trainer])
            screen = json.loads((folder / "stage_screen.json").read_text(encoding="utf-8"))
            self.assertEqual([t["arm"] for t in screen], ["deviator", "deviator", "meshgraphnet", "meshgraphnet"])
            self.assertTrue(all(t["epochs"] == 1 and t["parameters"]["total"] > 0 for t in screen))
            with self.assertRaises(SystemExit):  # nothing trained yet
                sweep.main(["promote", "--sweep", str(folder)])
            sweep.main(["run", "--sweep", str(folder), "--stage", "screen", "--all"])
            sweep.main(["run", "--sweep", str(folder), "--stage", "screen", "--index", "0"])  # done: skipped
            sweep.main(["promote", "--sweep", str(folder)])
            full = json.loads((folder / "stage_full.json").read_text(encoding="utf-8"))
            self.assertEqual(len(full), 2)
            for trial in full:
                candidates = [t for t in screen if t["arm"] == trial["arm"]]
                losses = {t["id"]: sweep.result_of(folder, t)["best_val_loss"] for t in candidates}
                self.assertEqual(trial["parent"], min(losses, key=losses.get))
                self.assertEqual(trial["epochs"], 2)
            sweep.main(["run", "--sweep", str(folder), "--stage", "full", "--all"])
            sweep.main(["finalize", "--sweep", str(folder)])
            seeds = json.loads((folder / "stage_seeds.json").read_text(encoding="utf-8"))
            # Seed 42 of each arm is its full run; seed 43 is new. The ablation runs on both seeds
            # with Deviator's selected configuration.
            self.assertEqual(sorted((t["arm"], t["seed"]) for t in seeds),
                             [("deviator", 43), (sweep.ABLATION, 42), (sweep.ABLATION, 43), ("meshgraphnet", 43)])
            deviator = next(t for t in full if t["arm"] == "deviator")
            for trial in seeds:
                if trial["arm"] == sweep.ABLATION:
                    self.assertEqual((trial["training"], trial["change_path"]), (deviator["training"], False))
            sweep.main(["run", "--sweep", str(folder), "--stage", "seeds", "--all"])
            ablation = next(t for t in seeds if t["arm"] == sweep.ABLATION)
            saved = json.loads((folder / ablation["output_dir"] / "config.json").read_text(encoding="utf-8"))
            self.assertFalse(saved["architecture"]["kwargs"]["change_path"])
            sweep.main(["report", "--sweep", str(folder)])
            results = pd.read_csv(folder / "results.csv")
            self.assertEqual(len(results), 10)
            self.assertTrue((results["status"] == "ok").all())
            summary = pd.read_csv(folder / "summary.csv")
            self.assertEqual(list(summary["arm"]), ["deviator", sweep.ABLATION, "meshgraphnet"])
            self.assertEqual(list(summary["seeds"]), [2, 2, 2])
            self.assertIn("test/difference_r2_mean", summary.columns)
            self.assertIn("Deviator without its change path", (folder / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
