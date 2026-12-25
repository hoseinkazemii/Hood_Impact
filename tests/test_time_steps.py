"""scripts/time_steps.py: each configuration goes through the trainer's own setup and is timed, not trained."""
import importlib.util
import json
from pathlib import Path

from test_benchmarks import build_bundle, write_campaign
from toy_data import SHARED_TRAINING_ARGS, write_dataset

SMALL = ["--width", "16", "--num-heads", "2", "--num-latents", "4", "--latent-layers", "1", "--temporal-layers", "1"]
FAST = ["--warmup", "1", "--steps", "2", "--val-batches", "1"]


def time_steps():
    path = Path(__file__).resolve().parents[1] / "scripts" / "time_steps.py"
    spec = importlib.util.spec_from_file_location("time_steps", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_models_are_timed_with_the_trainers_setup(tmp_path, capsys):
    bundle = build_bundle(write_campaign(tmp_path / "campaign"), "B3", refresh_curves=False, workers=1)
    out = tmp_path / "timing" / "b3.jsonl"
    records = time_steps().main(["--trainer", "benchmark", "--configs", "defaults", "--arms", "deviator",
                                 "transolver", *FAST, "--charge", "0.5", "--out", str(out), "--",
                                 "--bundle", str(bundle), "--device", "cpu", *SMALL])
    assert [r["arm"] for r in records] == ["deviator", "transolver"]
    for record in records:
        assert record["status"] == "ok", record["status"]
        assert record["train_step_s"] > 0 and record["val_batch_s"] > 0 and record["startup_s"] >= 0
        # The trainer's budget: 1,260 runs per epoch in batches of 8; 512 validation runs (here the whole 2).
        assert (record["train_batches_per_epoch"], record["val_batches_per_epoch"]) == (158, 1)
        assert record["trials"] == 12 and record["final_eval_batches"] > 0
    assert len(out.read_text().splitlines()) == 2
    assert not out.with_suffix("").exists()  # the per-configuration runs are deleted
    printed = capsys.readouterr().out
    assert "Sweep estimate" in printed and "sbatch --time=" in printed


def test_hood_models_are_timed_with_the_trainers_setup(tmp_path):
    root = write_dataset(tmp_path / "data")
    trainer = ["--inp-dir", str(root / "inp_files"), "--manifest", str(root / "manifest_local_edits.csv"),
               "--acceleration-dir", str(root / "output_history_acc"), *SHARED_TRAINING_ARGS, "--neighborhood-k", "3"]
    records = time_steps().main(["--trainer", "hood", "--configs", "defaults", "--arms", "deviator", *FAST,
                                 "--out", str(tmp_path / "hood.jsonl"), "--", *trainer])
    assert records[0]["status"] == "ok", records[0]["status"]
    assert json.loads((tmp_path / "hood.jsonl").read_text())["final_eval_batches"] > 0
