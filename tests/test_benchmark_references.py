"""scripts/benchmark_references.py and sweep.py's generalization report (ood_report.md) on the toy benchmark."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sweep
from test_benchmarks import SMALL_DEVIATOR, build_bundle, write_campaign


def benchmark_references():
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_references.py"
    spec = importlib.util.spec_from_file_location("benchmark_references", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_references_match_the_trainers_baselines_and_fill_the_report(tmp_path, capsys):
    from train_benchmark import main as train

    bundle = build_bundle(write_campaign(tmp_path / "campaign"), "B3", refresh_curves=False, workers=1)
    run = tmp_path / "run"
    train(["--bundle", str(bundle), "--device", "cpu", "--epochs", "1", "--batch-size", "2",
           "--train-runs-per-epoch", "4", *SMALL_DEVIATOR, "--wandb-mode", "disabled", "--output-dir", str(run)])
    folder = tmp_path / "sweep"
    spec = {"name": "toy", "trainer": "benchmark", "seeds": [42, 43],
            "trainer_args": ["--device", "cpu", "--bundle", str(bundle)]}
    sweep.write_json(folder / sweep.SPEC_FILE, spec)

    payload = benchmark_references().main(["--sweep", str(folder)])
    groups = payload["groups"]
    assert (folder / sweep.REFERENCES_FILE).is_file()
    assert set(groups) == {"validation", "test/seen_positions", "test/unseen_positions", "siblings"}
    assert set(groups["siblings"]["references"]) == {"copy_base", "nearest_design", "mean_curve", "ridge"}
    assert set(groups["test/unseen_positions"]["references"]) == {"copy_base"}  # no training run there
    # The toy's validation run at 20 mm has no valid training run at 20 mm: every reference leaves it out.
    assert (groups["validation"]["runs"], groups["validation"]["group_runs"]) == (1, 2)
    assert all(item["references"]["copy_base"]["effect"]["effect_r2"] == 0.0 for item in groups.values())
    assert np.isfinite(groups["siblings"]["references"]["ridge"]["sibling_sweeps"]["median_range_ratio"])

    # The trainer's own baselines on the same groups: the same runs, the same numbers.
    metrics = json.loads((run / "benchmark_metrics.json").read_text())
    for group, name in (("siblings", "copy_base"), ("siblings", "nearest_design"),
                        ("test/seen_positions", "copy_base"), ("test/unseen_positions", "copy_base")):
        trainer = sweep.lookup(metrics, f"{group}/baselines/{name}")
        ours = groups[group]["references"][name]
        assert ours["runs"] == trainer["runs"]
        for metric in ("effect/effect_r2", "curve/relative_l2", "effect/change_mae_pct_points"):
            np.testing.assert_allclose(sweep.lookup(ours, metric), sweep.lookup(trainer, metric), rtol=1e-6)

    # The report: two "seeds" of the same run, so every std is 0.
    final = pd.DataFrame([{"arm": "deviator", **sweep.held_out_metrics("benchmark", run)}] * 2)
    sweep.write_ood_report(folder, spec, final, ["deviator"])
    report = (folder / "ood_report.md").read_text(encoding="utf-8")
    assert "## test at load positions no training design is solved at (1 runs)" in report
    assert "*ridge on node offsets*" in report and "| rank correlation | range ratio |" in report
    table = pd.read_csv(folder / "ood_report.csv")
    assert set(table["group"]) == {"test/seen_positions", "test/unseen_positions", "siblings"}
    model = table[(table["kind"] == "model") & (table["group"] == "siblings")]
    assert model["seeds"].item() == 2 and model["effect/effect_r2_std"].item() == 0.0
    assert list(table[(table["kind"] == "reference") & (table["group"] == "siblings")]["name"]) == list(
        sweep.REFERENCE_NAMES.values())

    # The side experiment's tables: each baseline followed by itself with the base geometry.
    runs = pd.concat([final.assign(arm=arm, best_val_loss=0.1, parameters=10)
                      for arm in ("deviator", "transolver", "transolver_base_geometry")], ignore_index=True)
    before = (folder / "ood_report.md").read_bytes()
    sweep.write_base_geometry_report(folder, spec, runs, ["deviator", "transolver"])
    names = ["Deviator", "Transolver", "Transolver + base geometry"]
    assert list(pd.read_csv(folder / "base_geometry.csv")["name"]) == names
    table = pd.read_csv(folder / "base_geometry_ood.csv")
    assert list(table[(table["kind"] == "model") & (table["group"] == "siblings")]["name"]) == names
    assert (folder / "ood_report.md").read_bytes() == before

    # Without references.json: the trials' own two baselines.
    (folder / sweep.REFERENCES_FILE).unlink()
    sweep.write_ood_report(folder, spec, final, ["deviator"])
    table = pd.read_csv(folder / "ood_report.csv")
    assert list(table[(table["kind"] == "reference") & (table["group"] == "siblings")]["name"]) == [
        sweep.REFERENCE_NAMES["copy_base"], sweep.REFERENCE_NAMES["nearest_design"]]
