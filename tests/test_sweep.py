"""sweep.py: seeded equal-budget sampling, stage bookkeeping, and the whole protocol on the toy campaign."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import sweep
from toy_data import SHARED_TRAINING_ARGS, write_dataset


def toy_trainer_args(root):
    return ["--inp-dir", str(root / "inp_files"), "--manifest", str(root / "manifest_local_edits.csv"),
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
                else:
                    self.assertEqual(kwargs["node_encoder"], arm)
                    self.assertFalse([key for key in kwargs if "change" in key or key.startswith("neighborhood")])
        self.assertNotEqual(sweep.arm_seed(0, "transolver"), sweep.arm_seed(0, "geotransolver"))
        # The ablation: Deviator's flags with the change path off.
        model, kwargs = sweep.parse_trainer("hood", sweep.trainer_flags(sweep.ABLATION, {"lr": 3e-4}, {}))
        self.assertEqual((model, kwargs["change_path"]), ("deviator", False))
        # The side experiment's arms: a baseline's flags with the base geometry, which no main arm gets.
        for arm, base in sweep.BASE_GEOMETRY_ARMS.items():
            model, kwargs = sweep.parse_trainer("hood", sweep.trainer_flags(arm, {"lr": 3e-4}, {}))
            self.assertEqual((model, kwargs["base_geometry"]), (base, True))
            self.assertFalse(sweep.parse_trainer("hood", sweep.trainer_flags(base, {}, {}))[1]["base_geometry"])
        self.assertFalse(set(sweep.BASE_GEOMETRY_ARMS) & set(sweep.ARMS))

    def test_resume_source_is_the_newest_attempt_with_a_config_and_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Path(directory) / "trials" / "screen_000_deviator_s42"
            for stamp, files in (("20261225_100000", ["config.json", "last_model.pt"]),
                                 ("20261225_110000_000001", ["config.json", "best_model.pt"]),
                                 ("20261225_120000_000001", ["last_model.pt"]),  # stopped before its config
                                 ("20261225_130000_000001", ["train.log"])):     # stopped before any epoch
                attempt = trial.with_name(f"{trial.name}_attempt_{stamp}")
                attempt.mkdir(parents=True)
                for name in files:
                    (attempt / name).write_text("x")
            self.assertEqual(sweep.resume_source(trial).name, f"{trial.name}_attempt_20261225_110000_000001")
            self.assertIsNone(sweep.resume_source(trial.with_name("screen_001_deviator_s42")))

    def test_submit_line_carries_the_cluster(self):
        for machine, expected in (("x86_64", "sbatch --array=0-2 "), ("aarch64", "sbatch --account=bbqg-dtai-gh "
                                                                                 "--partition=ghx4 --array=0-2 ")):
            with mock.patch("platform.machine", return_value=machine), mock.patch("builtins.print") as printed:
                sweep.print_submit("sweeps/b3", "screen", 3)
            self.assertIn(expected, printed.call_args[0][0])

    def test_slurm_array_ranges(self):
        self.assertEqual(sweep.compress([0, 1, 2, 5, 7, 8]), "0-2,5,7-8")
        self.assertEqual(sweep.compress([3]), "3")

    def test_plan_refuses_options_it_sets_for_each_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            for extra in (["--model", "transolver"], ["--change-path", "false"], ["--seed", "1"],
                          ["--base-geometry", "true"]):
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
            with self.assertRaises(SystemExit):  # nothing selected yet
                sweep.main(["base-geometry", "--sweep", str(folder)])
            sweep.main(["finalize", "--sweep", str(folder)])
            sweep.main(["base-geometry", "--sweep", str(folder)])
            sweep.main(["finalize", "--sweep", str(folder), "--force"])  # a new selection drops the unstarted plan
            self.assertFalse((folder / "stage_basegeo.json").exists())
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
            self.assertIn("test/effect/effect_r2_mean", summary.columns)
            self.assertIn("test/curve/relative_l2_mean", summary.columns)
            self.assertIn("Deviator without its change path", (folder / "summary.md").read_text(encoding="utf-8"))

            # The side experiment: the selected baseline on both seeds, given the base geometry.
            main_reports = {name: (folder / name).read_bytes() for name in ("summary.csv", "summary.md")}
            self.assertFalse((folder / "base_geometry.md").exists())
            sweep.main(["base-geometry", "--sweep", str(folder)])
            side = sweep.load_stage(folder, "basegeo")
            baseline = next(t for t in full if t["arm"] == "meshgraphnet")
            self.assertEqual([(t["arm"], t["model"], t["seed"], t["parent"]) for t in side],
                             [("meshgraphnet_base_geometry", "meshgraphnet", seed, baseline["id"]) for seed in (42, 43)])
            for trial in side:
                self.assertEqual(trial["flags"], [*baseline["flags"], "--base-geometry", "true"])
                self.assertEqual(trial["epochs"], baseline["epochs"])
            sweep.main(["run", "--sweep", str(folder), "--stage", "basegeo", "--all"])
            config = json.loads((folder / side[0]["output_dir"] / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(config["architecture"]["kwargs"]["base_geometry"])
            for command in (["base-geometry"], ["finalize", "--force"]):  # started: the plan and selection stand
                with self.assertRaises(SystemExit):
                    sweep.main([*command, "--sweep", str(folder)])
            sweep.main(["report", "--sweep", str(folder)])
            for name, content in main_reports.items():  # the main comparison is untouched
                self.assertEqual((folder / name).read_bytes(), content, name)
            table = pd.read_csv(folder / "base_geometry.csv")
            self.assertEqual(list(table["arm"]), ["deviator", sweep.ABLATION, "meshgraphnet",
                                                  "meshgraphnet_base_geometry"])
            self.assertEqual(list(table["seeds"]), [2, 2, 2, 2])
            self.assertTrue(np.isfinite(table["test/effect/effect_r2_mean"]).all())
            self.assertIn("| MeshGraphNet + base geometry | 2 |",
                          (folder / "base_geometry.md").read_text(encoding="utf-8"))

    def test_lower_learning_rates_repeat_the_best_screen_trial_and_compete_in_the_promotion(self):
        def finish(folder, trial, loss):
            sweep.write_json(folder / trial["output_dir"] / "sweep_result.json",
                             {"id": trial["id"], "status": "ok", "best_val_loss": loss})

        with tempfile.TemporaryDirectory() as directory:
            root = write_dataset(Path(directory) / "data")
            folder = Path(directory) / "sweep"
            sweep.main(["plan", "--sweep", str(folder), "--trainer", "hood", "--arms", "deviator", "meshgraphnet",
                        "--trials", "3", "--keep", "2", "--epochs", "2", "--screen-epochs", "1", "--seeds", "42",
                        "--", *toy_trainer_args(root), "--wandb-mode", "disabled"])
            screen = sweep.load_stage(folder, "screen")
            with self.assertRaises(SystemExit):  # the screen has not finished
                sweep.main(["lower-lr", "--sweep", str(folder)])
            for trial, loss in zip(screen, (0.3, 0.1, 0.2, 0.6, 0.5, 0.4)):
                finish(folder, trial, loss)
            sweep.main(["promote", "--sweep", str(folder)])  # promoted before the lower rates were planned
            with self.assertRaises(SystemExit):  # inside the screen's range
                sweep.main(["lower-lr", "--sweep", str(folder), "--lrs", "2e-4"])
            sweep.main(["lower-lr", "--sweep", str(folder)])
            low = sweep.load_stage(folder, "lowlr")
            self.assertEqual([(t["parent"], t["training"]["lr"]) for t in low],
                             [(screen[1]["id"], 5e-5), (screen[1]["id"], 2e-5),
                              (screen[5]["id"], 5e-5), (screen[5]["id"], 2e-5)])
            for trial, parent in zip(low, (screen[1], screen[1], screen[5], screen[5])):
                # Only the learning rate differs from the repeated trial, in the trainer's flags too.
                self.assertEqual({**trial["training"], "lr": parent["training"]["lr"]}, parent["training"])
                self.assertEqual([trial[key] for key in ("model_options", "seed", "epochs", "arm")],
                                 [parent[key] for key in ("model_options", "seed", "epochs", "arm")])
                differ = [(a, b) for a, b in zip(trial["flags"], parent["flags"]) if a != b]
                self.assertEqual(differ, [(str(trial["training"]["lr"]), str(parent["training"]["lr"]))])
            with self.assertRaises(SystemExit):  # planned once
                sweep.main(["lower-lr", "--sweep", str(folder)])
            with self.assertRaises(SystemExit):  # the lower rates have not finished
                sweep.main(["promote", "--sweep", str(folder), "--force"])
            sweep.main(["run", "--sweep", str(folder), "--stage", "lowlr", "--index", "0"])  # the real trainer
            self.assertEqual(sweep.result_of(folder, low[0])["status"], "ok")
            for trial, loss in zip(low, (0.05, 0.9, 0.45, 0.7)):
                finish(folder, trial, loss)
            with mock.patch("builtins.print") as printed:
                sweep.main(["status", "--sweep", str(folder)])
            table = "\n".join(str(call.args[0]) for call in printed.call_args_list)
            self.assertIn("lr 5e-05: 0.05 | lr 2e-05: 0.9", table)
            with self.assertRaises(SystemExit):  # planned already
                sweep.main(["promote", "--sweep", str(folder)])
            sweep.main(["promote", "--sweep", str(folder), "--force"])
            full = sweep.load_stage(folder, "full")
            self.assertEqual([t["parent"] for t in full],
                             [low[0]["id"], screen[1]["id"], screen[5]["id"], low[2]["id"]])
            self.assertEqual(full[0]["training"]["lr"], 5e-5)
            finish(folder, full[0], 0.01)
            with self.assertRaises(SystemExit):  # a started full stage keeps its plan
                sweep.main(["promote", "--sweep", str(folder), "--force"])

    def test_rescreen_repeats_the_other_configurations_of_an_arm_that_is_best_below_the_range(self):
        def finish(trials, losses):
            for trial, loss in zip(trials, losses, strict=True):
                sweep.write_json(folder / trial["output_dir"] / "sweep_result.json",
                                 {"id": trial["id"], "status": "ok", "best_val_loss": loss})

        def call(*command):
            with mock.patch("builtins.print") as printed:
                sweep.main([command[0], "--sweep", str(folder), *command[1:]])
            return "\n".join(str(line.args[0]) for line in printed.call_args_list)

        with tempfile.TemporaryDirectory() as directory:
            root = write_dataset(Path(directory) / "data")
            folder = Path(directory) / "sweep"
            sweep.main(["plan", "--sweep", str(folder), "--trainer", "hood", "--arms", "deviator", "meshgraphnet",
                        "--trials", "3", "--keep", "2", "--epochs", "2", "--screen-epochs", "1", "--seeds", "42",
                        "--", *toy_trainer_args(root), "--wandb-mode", "disabled"])
            screen = sweep.load_stage(folder, "screen")
            finish(screen, (0.3, 0.1, 0.2, 0.6, 0.4, 0.5))
            with self.assertRaises(SystemExit):  # no lowlr stage yet
                call("rescreen")
            call("lower-lr")
            low = sweep.load_stage(folder, "lowlr")
            with self.assertRaises(SystemExit):  # the lower rates have not finished
                call("rescreen")
            finish(low, (0.15, 0.9, 0.45, 0.7))  # no arm is best below the range
            self.assertIn("go on with promote", call("rescreen"))
            self.assertFalse((folder / "stage_rescreen.json").exists())
            finish(low, (0.15, 0.9, 0.7, 0.05))  # MeshGraphNet is, at the second rate
            printed = call("rescreen")
            self.assertIn("SWEEP_STAGE=rescreen", printed)
            self.assertIn("--array=0-1 ", printed)
            again = sweep.load_stage(folder, "rescreen")
            self.assertEqual([(t["arm"], t["parent"], t["training"]["lr"]) for t in again],
                             [("meshgraphnet", screen[3]["id"], 2e-5), ("meshgraphnet", screen[5]["id"], 2e-5)])
            for trial, parent in zip(again, (screen[3], screen[5])):  # only the learning rate differs
                differ = [(a, b) for a, b in zip(trial["flags"], parent["flags"], strict=True) if a != b]
                self.assertEqual(differ, [("2e-05", str(parent["training"]["lr"]))])
                self.assertEqual([trial[key] for key in ("seed", "epochs")], [parent[key] for key in ("seed", "epochs")])
            with self.assertRaises(SystemExit):  # planned once
                call("rescreen")
            with self.assertRaises(SystemExit):  # it has not finished
                call("promote")
            call("run", "--stage", "rescreen", "--index", "0")  # the real trainer
            self.assertEqual(sweep.result_of(folder, again[0])["status"], "ok")
            finish(again, (0.8, 0.01))
            self.assertIn(f"before: 0.05 ({low[3]['id']}) | rescreen at lr 2e-05: 0.01 ({again[1]['id']})",
                          call("status"))
            call("promote")
            self.assertEqual([t["parent"] for t in sweep.load_stage(folder, "full")],
                             [screen[1]["id"], low[0]["id"], again[1]["id"], low[3]["id"]])

    def test_a_stopped_trial_resumes_from_its_checkpoint(self):
        import train_hood
        from deviator.training import LAST_CHECKPOINT, Trainer
        with tempfile.TemporaryDirectory() as directory:
            root = write_dataset(Path(directory) / "data")
            folder = Path(directory) / "sweep"
            sweep.main(["plan", "--sweep", str(folder), "--trainer", "hood", "--arms", "deviator", "--trials", "1",
                        "--keep", "1", "--epochs", "2", "--screen-epochs", "2", "--seeds", "42", "--",
                        *toy_trainer_args(root), "--neighborhood-k", "3"])
            spec = json.loads((folder / sweep.SPEC_FILE).read_text(encoding="utf-8"))
            trial = json.loads((folder / "stage_screen.json").read_text(encoding="utf-8"))[0]
            output_dir = folder / trial["output_dir"]
            # The command run_trial runs, stopped by a time limit after its first epoch.
            command = [*spec["trainer_args"], *trial["flags"], "--epochs", "2", "--seed", "42",
                       "--output-dir", str(output_dir.resolve())]
            original = Trainer.save_checkpoint

            def save_then_stop(trainer, filename):
                original(trainer, filename)
                if Path(filename).name == LAST_CHECKPOINT and len(trainer.train_losses) == 1:
                    raise RuntimeError("simulated time limit")

            with mock.patch.object(Trainer, "save_checkpoint", save_then_stop), self.assertRaises(RuntimeError):
                train_hood.main(command)
            first_epoch = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
            self.assertNotIn("resumed_after_epoch", first_epoch["training"])
            sweep.main(["run", "--sweep", str(folder), "--stage", "screen", "--index", "0"])
            result = sweep.result_of(folder, trial)
            self.assertEqual((result["status"], result["epochs_run"]), ("ok", 2))
            self.assertTrue(result["resumed_from"].startswith(output_dir.name + "_attempt_"))
            saved = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["training"]["resumed_after_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
