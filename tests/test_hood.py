"""The hood local-edit dataset and train_hood.py: loading, splits, edit-effect scores, a toy run,
resume after an interruption, the preflight check and the Delta launcher."""
import json
import re
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch

import train_hood
from deviator.data.dataset import Scalers
from deviator.data.hood import (
    HoodData, HoodGeometry, base_reference_curves, hood_splits, load_hood_data, sample_design, sample_location,
    sample_number,
)
from deviator.inference import Predictor
from deviator.metrics.benchmarks import split_scores
from deviator.metrics.hood import local_edit_report
from deviator.models import DEVIATOR_DEFAULTS, MODEL_DEFAULTS, SHARED_DEFAULTS
from deviator.models.change_detection import DesignChangeDetector, change_summary
from deviator.models.deviator import register_design_changes
from deviator.training import BEST_CHECKPOINT, LAST_CHECKPOINT, Trainer
from toy_data import CHANGES, FIRST_LABEL, INNER_PANEL, RAW_TIMES, curve, impact, mesh, training_args, write_dataset

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "train_hood.sbatch"
EDITED_SAMPLES = [143, 144, 285, 286, 427, 428, 569, 570]  # N1-N4 at locations 1 and 2


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("toy") / "data")


def hood_data(root, **options):
    root = Path(root)
    return HoodData(inp_dir=str(root / "inp_files"), manifest_path=str(root / "manifest_local_edits.csv"),
                    acceleration_dir=str(root / "output_history_acc"), **options)


def load(root, include_base=False, **options):
    hood = hood_data(root, **options)
    geometry, manifest, _ = HoodGeometry.from_manifest(hood.manifest_path, hood.inp_dir)
    return hood, geometry, load_hood_data(hood, geometry, manifest, include_base=include_base)


# ---------------------------------------------------------------------------------------- data
def test_sample_numbers_put_one_location_in_one_slot():
    assert sample_number(54, 9) == 54 * 142 + 9
    assert (sample_design(54 * 142 + 9), sample_location(54 * 142 + 9)) == (54, 9)
    assert (sample_design(142), sample_location(142)) == (0, 142)
    with pytest.raises(ValueError):
        sample_number(1, 143)


def test_loader_skips_design_6_and_builds_each_edit(dataset):
    _, _, data = load(dataset, time_subsample_stride=1)
    assert data["samples"] == EDITED_SAMPLES
    assert data["source_runs"] == list(range(4, 12))
    assert data["designs"] == [1, 1, 2, 2, 3, 3, 4, 4]
    np.testing.assert_array_equal(data["meshes"][0], mesh(1))
    np.testing.assert_array_equal(data["meshes"][2], mesh(2))
    assert float(data["meshes"][2][14, 2]) == 3.0  # grid point (2, 2): node 34, row 14
    # One shared, read-only mesh per design.
    assert data["meshes"][0] is data["meshes"][1]
    assert not data["meshes"][0].flags.writeable
    np.testing.assert_allclose(data["loads"][1], impact(2))
    np.testing.assert_allclose(data["responses"][3], curve(2, 2), rtol=1e-6)


def test_far_role_excluded_before_loading_curves(tmp_path):
    root = write_dataset(tmp_path / "data")
    manifest = pd.read_csv(root / "manifest_local_edits.csv")
    manifest.loc[manifest.run == 4, "role"] = "far"
    manifest.loc[manifest.run == 6, "role"] = "twin"  # the same location on another design
    manifest.to_csv(root / "manifest_local_edits.csv", index=False)
    (root / "output_history_acc" / "HoodImpact_4_SAE1000_interp1000.csv").unlink()
    assert load(root)[2]["source_runs"] == list(range(5, 12))
    assert load(root, include_base=True)[2]["source_runs"] == [1, 2, 3, *range(5, 12)]


def test_curve_sampling_keeps_stride_and_truncation(tmp_path):
    stride = HoodData().time_subsample_stride
    time = np.linspace(0.0, 0.025, 5 * stride + 3).astype(np.float32)
    acceleration = (7.0 + np.arange(len(time)) ** 2).astype(np.float32)
    pd.DataFrame({"Time": time, "A(in g)": acceleration}).to_csv(
        tmp_path / "HoodImpact_1_SAE1000_interp1000.csv", index=False)
    sampled_time, sampled = HoodData(acceleration_dir=str(tmp_path)).load_curve(1)
    np.testing.assert_allclose(sampled_time, time[::stride], rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(sampled, acceleration[::stride])
    cut = float(time[4 * stride])
    sampled_time, sampled = HoodData(acceleration_dir=str(tmp_path), time_subsample_stride=3,
                                     max_train_time=cut).load_curve(1)
    keep = time <= cut
    np.testing.assert_allclose(sampled_time, time[keep][::3], rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(sampled, acceleration[keep][::3])
    with pytest.raises(ValueError):
        HoodData(time_subsample_stride=0)


def test_base_reference_curves(dataset):
    curves, times = base_reference_curves(hood_data(dataset, time_subsample_stride=2))
    assert sorted(curves) == [1, 2, 3]
    np.testing.assert_allclose(times, RAW_TIMES[::2], rtol=1e-6)
    np.testing.assert_allclose(curves[2], curve(0, 2)[::2], rtol=1e-6)
    assert load(dataset, include_base=True)[2]["samples"][:3] == [1, 2, 3]


def test_splits_hold_out_whole_designs(dataset):
    data = load(dataset)[2]
    splits = hood_splits(data, [4], [3])
    assert splits["train"] == {"design_ids": [1, 2], "samples": [143, 144, 285, 286]}
    assert splits["validation"] == {"design_ids": [3], "samples": [427, 428]}
    assert splits["test"] == {"design_ids": [4], "samples": [569, 570]}
    for test, val, message in (([4], [4], "overlap"), ([0], [3], "cannot be held out"),
                               ([9], [3], "no loaded runs"), ([], [3], "nonempty")):
        with pytest.raises(ValueError, match=message):
            hood_splits(data, test, val)


def test_change_table_must_match_the_base_deck(tmp_path):
    root = write_dataset(tmp_path / "data")
    pd.DataFrame([(21, 1.0, 0.0, 0.5, 2.0)], columns=["label", "x", "y", "z_design6", "dz"]).to_csv(
        root / "design_changes" / "N1_changed_nodes.csv", index=False)
    geometry, _, _ = HoodGeometry.from_manifest(root / "manifest_local_edits.csv", root / "inp_files")
    with pytest.raises(ValueError, match="not design 6"):
        geometry.mesh(1)


def test_detector_registers_every_design_without_node_ids(dataset):
    # Step 1 of Deviator: its detector, with design 6's inner panel as the reference.
    _, geometry, data = load(dataset)
    model = mock.Mock(design_changes=None,
                      change_detector=DesignChangeDetector(geometry.base_xyz, geometry.faces, kind="shell"))
    changes, summary = register_design_changes(model, data["meshes"], data["designs"], lambda m: m, geometry.cells)
    report = change_summary(changes, lambda d: f"N{d}")
    # The 16 lifted design-6 nodes and the 16 lifted nodes of N2.
    change, lifted = changes[2], sorted(label - FIRST_LABEL for label, *_ in CHANGES["N2"])
    base_side, own = change["side"] == 0, change["side"] == 1
    np.testing.assert_array_equal(change["rows"][own], lifted)
    assert (change["rows"][base_side] == -1).all()
    np.testing.assert_allclose(change["static"][base_side, :3], INNER_PANEL[lifted])
    np.testing.assert_allclose(change["static"][own, :3] + change["static"][own, 3:], mesh(2)[lifted], atol=1e-5)
    assert (change["static"][:, 5] > 0).all()  # every offset points up, as the edit
    assert (report["N2"]["reference_side"], report["N2"]["design_side"]) == (16, 16)
    assert summary["registered_meshes"] == 4
    assert summary["tokens"].startswith("detected")
    assert model.design_changes.lookup(np.asarray(data["meshes"][2])) == 1


def test_report_scores_effects_against_design_6(dataset):
    hood, _, data = load(dataset, time_subsample_stride=1)
    curves, times = base_reference_curves(hood)
    truth = data["responses"]

    def split(indices, predictions):
        subset = mock.Mock(samples=[data["samples"][i] for i in indices], times=[data["times"][i] for i in indices])
        return subset, np.concatenate(predictions), np.concatenate([truth[i] for i in indices])

    n2_truth, n2_base = [truth[2], truth[3]], [curves[1], curves[2]]
    for label, (prediction, expected) in {"perfect": (n2_truth, 1.0), "copy_base": (n2_base, 0.0)}.items():
        report, runs = local_edit_report({"train": split((0, 1), [truth[0], truth[1]]),
                                          "validation": split((2,), prediction[:1]),
                                          "test": split((2, 3), prediction)},
                                         curves, times, hood.manifest_path)
        test = report["splits"]["test"]
        assert test["effect"]["effect_r2"] == pytest.approx(expected, abs=1e-6), label
        # Sibling copy = design 6 + N1's true effect at the same location (same site, same sign).
        effect_n1 = [truth[i] - curves[i + 1] for i in (0, 1)]
        effect_n2 = [n2_truth[i] - n2_base[i] for i in (0, 1)]
        manual = 1 - sum(np.square(a - b).sum() for a, b in zip(effect_n1, effect_n2)) / sum(
            np.square(b).sum() for b in effect_n2)
        assert test["baselines"]["sibling_copy"]["effect"]["effect_r2"] == pytest.approx(manual, abs=1e-5)
        assert test["baselines"]["sibling_copy"]["runs"] == 2
        assert len(test["effect"]["windows_effect_r2"]) == 3
        assert sorted(runs["split"].unique()) == ["test", "train", "validation"]
        # Relative L2 of each run's whole curve, mean over runs; copy_base scores design 6's curve.
        copy_l2 = np.mean([np.linalg.norm(b - t) / np.linalg.norm(t) for b, t in zip(n2_base, n2_truth)])
        assert test["baselines"]["copy_base"]["curve"]["relative_l2"] == pytest.approx(copy_l2, rel=1e-6)
        assert test["curve"]["relative_l2"] == pytest.approx(0.0 if label == "perfect" else copy_l2, abs=1e-6)
        assert runs.loc[runs["split"] == "test", "relative_l2"].mean() == pytest.approx(test["curve"]["relative_l2"])
        # The same layout and names as a benchmark split (deviator.metrics.scores).
        bench = split_scores(np.full((2, 3), 2.0), np.full((2, 3), 2.0), np.ones((2, 3)))
        for group in ("curve", "headline"):
            assert set(test[group]) == set(bench[group])
        assert set(test["effect"]) == set(bench["effect"]) | {"windows_effect_r2"}
        assert set(test["baselines"]["copy_base"]) == set(bench["baselines"]["copy_base"])


# ------------------------------------------------------------------------------- a toy training run
@pytest.fixture(scope="module")
def trained(dataset, tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("trained") / "run"
    results = train_hood.main(training_args(dataset, run_dir, "--epochs", "1", "--dropout", "0",
                                            "--time-subsample-stride", "2"))
    return run_dir, results


def test_run_writes_its_artifacts(trained):
    run_dir, results = trained
    assert set(results) == {"best", "last"}
    for checkpoint in results.values():
        assert set(checkpoint) == {"train", "validation", "test"}
        assert all(set(m) == {"mse", "rmse", "mae", "r2"} and np.isfinite(list(m.values())).all()
                   for m in checkpoint.values())
    for artifact in (BEST_CHECKPOINT, LAST_CHECKPOINT, "config.json", "splits.json", "scalers.joblib",
                     "prediction_times.npy", "design_change_nodes.npz", "design_change_nodes.json",
                     "design_change_detector.npz", "local_edit_samples.csv", "training_history.json", "training.log",
                     "wandb_run.json", "metrics.json", "train_acceleration_histories.csv",
                     "validation_acceleration_histories.csv", "test_acceleration_histories.csv",
                     "local_edit_metrics.json", "local_edit_runs.csv", "last_checkpoint/metrics.json",
                     "last_checkpoint/test_acceleration_histories.csv", "last_checkpoint/local_edit_metrics.json"):
        assert (run_dir / artifact).is_file(), artifact
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert (saved["format_version"], saved["architecture"]["name"]) == (3, "Deviator")
    assert set(saved["architecture"]["kwargs"]) == {*SHARED_DEFAULTS, *DEVIATOR_DEFAULTS}
    assert saved["prediction_grid"]["time_points"] == len(RAW_TIMES[::2])
    assert saved["prediction_grid"]["fourier_frequencies_hz"][0] == pytest.approx(20.0)
    assert saved["data"]["time_subsample_stride"] == 2
    splits = json.loads((run_dir / "splits.json").read_text(encoding="utf-8"))
    assert (splits["train"]["samples"], splits["validation"]["samples"], splits["test"]["samples"]) == (
        [143, 144, 285, 286], [427, 428], [569, 570])


def test_run_reloads_and_predicts_in_physical_units_with_training_only_scalers(trained):
    run_dir, _ = trained
    expected_times = RAW_TIMES[::2].astype(np.float32)
    predictor = Predictor.from_run(run_dir)
    np.testing.assert_allclose(predictor.time_points, expected_times, rtol=1e-6, atol=1e-9)
    # Every scaler comes from the training designs N1 and N2 only.
    scalers, train_runs = predictor.scalers, [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert float(predictor.model.time_mean) == pytest.approx(float(scalers.time.mean_[0]))
    for scaler, values in (
        (scalers.mesh, np.concatenate([mesh(d) for d, _ in train_runs]).astype(np.float64)),
        (scalers.load, np.asarray([impact(loc) for _, loc in train_runs], dtype=np.float64)),
        (scalers.time, np.tile(expected_times, 4).astype(np.float64).reshape(-1, 1)),
        (scalers.response, np.concatenate([curve(d, loc)[::2] for d, loc in train_runs]).reshape(-1, 1)),
    ):
        np.testing.assert_allclose(scaler.mean_, values.mean(axis=0), rtol=1e-5, atol=1e-6)
        std = values.std(axis=0)  # StandardScaler reports a constant column's scale as 1
        np.testing.assert_allclose(scaler.scale_, np.where(std > 0, std, 1.0), rtol=1e-5, atol=1e-6)

    exported = pd.read_csv(run_dir / "test_acceleration_histories.csv")
    assert len(exported) == 2 * len(expected_times)
    for location in (1, 2):
        rows = exported[exported["sample"] == 142 * 4 + location]
        prediction = predictor.predict(mesh(4), impact(location))
        np.testing.assert_allclose(rows["time"], expected_times, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(rows["acceleration_true_g"], curve(4, location)[::2], rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(prediction, rows["acceleration_pred_g"], rtol=2e-5, atol=2e-5)
    # Train histories come from an unshuffled pass, so rows follow sample order.
    assert pd.read_csv(run_dir / "train_acceleration_histories.csv")["sample"].tolist() == np.repeat(
        [143, 144, 285, 286], len(expected_times)).tolist()

    # The saved grid passed explicitly is not subsampled again; the output is in physical units.
    explicit = predictor.predict(mesh(4), impact(1), time_points=predictor.time_points)
    np.testing.assert_allclose(explicit, predictor.predict(mesh(4), impact(1)))
    checkpoint = torch.load(run_dir / BEST_CHECKPOINT, map_location="cpu", weights_only=True)
    for key, value in predictor.model.state_dict().items():
        torch.testing.assert_close(value, checkpoint["model_state_dict"][key])
    mesh_tensor = torch.from_numpy(scalers.transform_mesh(mesh(4))).float()
    load_tensor = torch.from_numpy(scalers.transform_load(np.asarray(impact(1), np.float32))).float().unsqueeze(0)
    time_tensor = torch.from_numpy(scalers.transform_time(predictor.time_points)).float()
    with torch.no_grad():
        normalized = predictor.model(mesh_tensor, torch.zeros(len(mesh_tensor), dtype=torch.long), load_tensor,
                                     time_tensor, torch.zeros(len(time_tensor), dtype=torch.long), batch_size=1).numpy()
    np.testing.assert_allclose(explicit, normalized * scalers.response.scale_[0] + scalers.response.mean_[0],
                               rtol=1e-6, atol=1e-5)


def test_defaults_are_the_dataset_and_the_best_model(tmp_path):
    args = train_hood.parse_args(["--device", "cpu", "--output-dir", str(tmp_path), "--wandb-mode", "disabled"])
    assert Path(train_hood.hood_data(args).manifest_path).as_posix().endswith(
        "HoodImpact_LocalEdits/manifest_local_edits.csv")
    assert (args.test_designs, args.val_designs, args.train_on_base_design) == ([54], [55], False)
    assert {key: getattr(args, key) for key in MODEL_DEFAULTS} == MODEL_DEFAULTS
    assert (args.epochs, args.batch_size, args.lr, args.weight_decay, args.seed, args.time_subsample_stride) == (
        100, 8, 3e-4, 1e-5, 42, 16)


def test_removed_options_are_not_accepted():
    for option, value in (("--data-format", "localedits"), ("--design-change-features", "edit"),
                          ("--change-locality", "true"), ("--local-latents", "0"), ("--neighborhood-scale-mm", "0"),
                          ("--impact-coords-path", "x.csv"), ("--reference-response", "true"),
                          ("--teacher-forcing-chunks", "3"), ("--decoder", "mesh_only")):
        with pytest.raises(SystemExit):
            train_hood.parse_args([option, value])


# ------------------------------------------------------------------------------------------ resume
def run_args(dataset, path, *extra):
    return training_args(dataset, path, "--epochs", "4", "--dropout", "0.1", *extra)


def resume_args(source, output):
    return ["--resume-from", str(source), "--output-dir", str(output), "--device", "cpu", "--wandb-mode", "disabled"]


def interrupt_after_two_epochs(dataset, path):
    original = Trainer.save_checkpoint

    def save_then_interrupt(trainer, filename):
        original(trainer, filename)
        if Path(filename).name == LAST_CHECKPOINT and len(trainer.train_losses) == 2:
            raise RuntimeError("simulated job timeout")

    with mock.patch.object(Trainer, "save_checkpoint", save_then_interrupt):
        with pytest.raises(RuntimeError, match="simulated job timeout"):
            train_hood.main(run_args(dataset, path))


def test_resume_preserves_training_state_and_finishes_original_target(tmp_path, dataset):
    source, resumed, baseline = (tmp_path / name for name in ("source", "resumed", "baseline"))
    interrupt_after_two_epochs(dataset, source)
    checkpoint = torch.load(source / LAST_CHECKPOINT, weights_only=True)
    completed = len(checkpoint["train_losses"])
    source_bytes = {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()}
    original_load = Trainer.load_checkpoint

    def load_and_verify(trainer, filename):
        restored = original_load(trainer, filename)
        assert len(trainer.train_losses) == completed
        assert trainer.scheduler.state_dict() == checkpoint["scheduler_state_dict"]
        assert trainer.optimizer.state_dict()["param_groups"] == checkpoint["optimizer_state_dict"]["param_groups"]
        for key, value in trainer.model.state_dict().items():
            torch.testing.assert_close(value, checkpoint["model_state_dict"][key], atol=0, rtol=0)
        return restored

    with mock.patch.object(Trainer, "load_checkpoint", load_and_verify), mock.patch.object(
            Scalers, "fit", side_effect=AssertionError("Resume must reuse the saved scalers")):
        train_hood.main(resume_args(source, resumed))
    assert source_bytes == {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()}
    history = json.loads((resumed / "training_history.json").read_text())
    assert len(history["train_losses"]) == len(history["val_losses"]) == 4
    assert history["train_losses"][:completed] == checkpoint["train_losses"]
    saved = json.loads((resumed / "config.json").read_text())
    assert saved["training"]["resumed_after_epoch"] == completed
    assert saved["architecture"]["kwargs"]["neighborhood_layers"] == 2
    assert saved["data"]["time_subsample_stride"] == 1
    for name in ("test_acceleration_histories.csv", "local_edit_metrics.json", "design_change_nodes.npz"):
        assert (resumed / name).is_file(), name
    final = torch.load(resumed / LAST_CHECKPOINT, weights_only=True)
    assert final["completed_epochs"] == final["scheduler_state_dict"]["last_epoch"] == 4
    # Resuming reproduces uninterrupted optimization, including dropout RNG and shuffled batches.
    train_hood.main(run_args(dataset, baseline))
    expected = torch.load(baseline / LAST_CHECKPOINT, weights_only=True)
    assert final["train_losses"] == expected["train_losses"]
    assert final["val_losses"] == expected["val_losses"]
    for key, value in final["model_state_dict"].items():
        torch.testing.assert_close(value, expected["model_state_dict"][key], atol=0, rtol=0)


def test_resume_rejects_changed_settings_splits_other_formats_and_existing_output(tmp_path, dataset):
    source = tmp_path / "source"
    interrupt_after_two_epochs(dataset, source)
    for option, value in (("--epochs", "100"), ("--time-subsample-stride", "16"), ("--neighborhood-layers", "0"),
                          ("--test-designs", "3"), ("--model", "transolver")):
        with pytest.raises(SystemExit):
            train_hood.parse_args(["--resume-from", str(source), option, value])
    with pytest.raises(FileExistsError):
        train_hood.main(["--resume-from", str(source), "--output-dir", str(source), "--device", "cpu"])
    changed = load(dataset, time_subsample_stride=1)[2]
    changed["samples"][0] = 3  # a training run moved to another sample
    with mock.patch.object(train_hood, "load_hood_data", return_value=changed):
        with pytest.raises(ValueError, match="differ from the resumed run's split"):
            train_hood.main(resume_args(source, tmp_path / "changed"))
    # Runs of an earlier code version (config format 1 or 2) are not read.
    path = source / "config.json"
    saved = json.loads(path.read_text())
    path.write_text(json.dumps({**saved, "format_version": 2}))
    with pytest.raises(SystemExit):
        train_hood.parse_args(["--resume-from", str(source)])


def test_resume_keeps_its_saved_split_and_settings(tmp_path, dataset):
    source = tmp_path / "source"
    interrupt_after_two_epochs(dataset, source)
    resumed = train_hood.parse_args(["--resume-from", str(source), "--batch-size", "2"])
    assert (resumed.test_designs, resumed.val_designs) == ([4], [3])
    assert resumed.resume_splits["train"]["design_ids"] == [1, 2]
    assert (resumed.epochs, resumed.width, resumed.neighborhood_k) == (4, 16, 3)
    assert resumed.inp_dir == str((dataset / "inp_files").resolve())


def test_checkpoint_write_failure_preserves_previous_file(tmp_path):
    path = tmp_path / LAST_CHECKPOINT
    path.write_bytes(b"previous complete checkpoint")
    trainer = mock.Mock()
    trainer.checkpoint_state.return_value = {}

    def fail_write(state, filename):
        Path(filename).write_bytes(b"partial next checkpoint")
        raise OSError("disk write interrupted")

    with mock.patch("torch.save", side_effect=fail_write), pytest.raises(OSError, match="interrupted"):
        Trainer.save_checkpoint(trainer, str(path))
    assert path.read_bytes() == b"previous complete checkpoint"
    assert not path.with_suffix(".pt.tmp").exists()


def test_resume_recovers_timeout_between_best_and_latest_writes(tmp_path, dataset):
    source = tmp_path / "source"
    original = Trainer.save_checkpoint

    def interrupt_after_best(trainer, filename):
        original(trainer, filename)
        if Path(filename).name == BEST_CHECKPOINT and len(trainer.train_losses) == 2:
            raise RuntimeError("timeout between checkpoint writes")

    with mock.patch.object(Trainer, "save_checkpoint", interrupt_after_best), mock.patch.object(
            Trainer, "validate", side_effect=[(2.0, 1.0), (1.0, 1.0)]):
        with pytest.raises(RuntimeError, match="between checkpoint writes"):
            train_hood.main(run_args(dataset, source))
    assert len(torch.load(source / LAST_CHECKPOINT, weights_only=True)["train_losses"]) == 1
    assert Path(train_hood.parse_args(["--resume-from", str(source)]).resume_from).name == BEST_CHECKPOINT
    resumed = tmp_path / "resumed"
    train_hood.main(resume_args(source, resumed))
    assert json.loads((resumed / "config.json").read_text())["training"]["resumed_after_epoch"] == 2


# ----------------------------------------------------------------------------- preflight, launcher
def test_preflight_passes_on_the_campaign_layout_and_fails_on_a_missing_curve(tmp_path, capsys):
    root = write_dataset(tmp_path / "data", full=True)  # design 6 at 142 locations, every edit at 18
    run_dir = tmp_path / "unused"
    assert train_hood.main(training_args(root, run_dir, "--preflight")) == 0
    out = capsys.readouterr().out
    assert "Preflight passed." in out and "GPU probe: skipped" in out
    assert not run_dir.exists()  # nothing is written
    (root / "output_history_acc" / "HoodImpact_150_SAE1000_interp1000.csv").unlink()
    assert train_hood.main(training_args(root, run_dir, "--preflight")) == 1
    assert "PREFLIGHT FAILED" in capsys.readouterr().err


def test_launcher_passes_only_trainer_options(capsys):
    with pytest.raises(SystemExit):
        train_hood.parse_args(["--help"])
    known = set(re.findall(r"--[a-z][a-z-]+", capsys.readouterr().out))
    script = LAUNCHER.read_text(encoding="utf-8")
    block = script[script.index("ARGS=("):script.index("printf 'Node:")]
    used = set(re.findall(r"(?<![\w-])--[a-z][a-z-]+", block)) | {"--preflight"}
    assert used <= known, used - known
    assert "train_hood.py --preflight" in script
