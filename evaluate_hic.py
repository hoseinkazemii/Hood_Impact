"""HIC15 results of a hood training run (train_hood.py): the paper's HIC numbers.

Reads the run's exported histories (train / validation / test, best checkpoint) and
``local_edit_runs.csv``, recomputes exact HIC15 for every run, and adds the full-resolution
simulation HIC (1000-point SAE1000 history) of each run and of design 6 at the same location,
to show what the 63-point time grid costs.

Scores and names are those of deviator.metrics.scores (as in ``local_edit_metrics.json``):
  headline  HIC15: r2, mae, mape_pct, plus rmse, bias, max_abs_pct and the share within 5 / 10 %
  effect    the change c = 100 * (HIC / HIC_D6 - 1), design 6 at the same location:
            change_r2 (about zero: copying design 6 scores 0), change_mae_pct_points,
            change_slope, plus the sign agreement where |c| >= 3 %
  baselines copy_base (design 6), sibling_copy and location_mean (the HIC of the report's
            baseline curves, from ``local_edit_runs.csv``), each beside the model on its runs

Outputs (in the run directory):
    hic_results.csv    one row per run, every split
    hic_metrics.json   per split, per class (train) and per role (validation/test)

Usage:
    python evaluate_hic.py runs/hood/<run>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deviator.data.hood import BASE_DESIGN, MANIFEST_FILE
from deviator.metrics.hic import batched_hic
from deviator.metrics.scores import change_scores, headline_scores, percent_change

SPLITS = {"train": "train_acceleration_histories.csv",
          "validation": "validation_acceleration_histories.csv",
          "test": "test_acceleration_histories.csv"}
BANDS = (5.0, 10.0)


# ------------------------------------------------------------------------- data


def resolve_data_dir(run_dir, explicit):
    if explicit is not None:
        return Path(explicit).resolve()
    recorded = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["data"]["acceleration_dir"]
    name = Path(recorded).parent.name
    for candidate in (Path(recorded).parent, Path(__file__).resolve().parent / "Data" / name):
        if (candidate / "output_history_acc").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(f"Dataset {name} not found; pass --data-dir")


def load_histories(run_dir):
    """{sample: (time, truth, prediction)} over every split."""
    curves = {}
    for split, file_name in SPLITS.items():
        frame = pd.read_csv(run_dir / file_name)
        for sample, group in frame.groupby("sample", sort=True):
            curves[int(sample)] = (group["time"].to_numpy(np.float64),
                                   group["acceleration_true_g"].to_numpy(np.float64),
                                   group["acceleration_pred_g"].to_numpy(np.float64))
    return curves


def load_full_resolution(data_dir, run):
    matches = sorted((data_dir / "output_history_acc").glob(f"HoodImpact_{run}_*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one history file for run {run}, found {len(matches)}")
    frame = pd.read_csv(matches[0], usecols=["Time", "A(in g)"])
    return frame["Time"].to_numpy(np.float64), frame["A(in g)"].to_numpy(np.float64)


def hic_full(histories):
    """HIC15 of full-resolution histories, batched over those sharing a time grid."""
    out = np.empty(len(histories))
    groups = {}
    for index, (time, _) in enumerate(histories):
        groups.setdefault((len(time), round(time[1] - time[0], 12), round(time[-1], 9)), []).append(index)
    for indices in groups.values():
        time = histories[indices[0]][0]
        out[indices] = batched_hic(time, np.stack([histories[i][1] for i in indices]))
    return out


# ----------------------------------------------------------------------- metrics


def hic_summary(truth, prediction):
    """deviator.metrics.scores.headline_scores of HIC15, plus HIC-specific spreads."""
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    error = prediction - truth
    relative = 100.0 * error / truth
    summary = {**headline_scores(truth, prediction), "rmse": float(np.sqrt(np.mean(error ** 2))),
               "bias": float(error.mean()), "max_abs_pct": float(np.abs(relative).max())}
    for band in BANDS:
        summary[f"within_{band:g}_pct"] = float(np.mean(np.abs(relative) <= band) * 100.0)
    return summary


def change_summary(true_change, predicted_change):
    """deviator.metrics.scores.change_scores of the HIC change, plus the sign agreement on clear changes."""
    true_change, predicted_change = np.asarray(true_change, float), np.asarray(predicted_change, float)
    large = np.abs(true_change) >= 3.0
    return {**change_scores(true_change, predicted_change),
            "sign_agreement_pct_where_true_change_ge_3pct":
                float(np.mean(np.sign(predicted_change[large]) == np.sign(true_change[large])) * 100.0)
                if large.any() else None,
            "runs_with_true_change_ge_3pct": int(large.sum())}


def scored(rows, truth, prediction):
    """{"runs", "headline", "effect"} of one HIC prediction column against ``truth`` (sampled grid)."""
    return {"runs": int(len(rows)), "headline": hic_summary(rows[truth], rows[prediction]),
            "effect": change_summary(percent_change(rows[truth], rows["hic_base"]),
                                     percent_change(rows[prediction], rows["hic_base"]))}


def summarize(rows):
    baselines = {"copy_base": scored(rows, "hic_true", "hic_base")}
    for name, column in (("sibling_copy", "hic_sibling"), ("location_mean", "hic_location_mean")):
        have = rows[rows[column].notna()]
        if len(have):
            baselines[name] = {**scored(have, "hic_true", column),
                               "model_on_same_runs": scored(have, "hic_true", "hic_pred")}
    return {
        **scored(rows, "hic_true", "hic_pred"),
        "designs": sorted(rows["design"].unique(), key=lambda n: int(n[1:])),
        "baselines": baselines,
        "full_resolution": {
            "headline": hic_summary(rows["hic_true_full"], rows["hic_pred"]),
            "copy_base_headline": hic_summary(rows["hic_true_full"], rows["hic_base_full"]),
            "sampled_simulation_headline": hic_summary(rows["hic_true_full"], rows["hic_true"]),
        },
    }


# ------------------------------------------------------------------------ build


def build_results(run_dir, data_dir):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    stride = int(config["data"]["time_subsample_stride"])
    runs = pd.read_csv(run_dir / "local_edit_runs.csv")
    manifest = pd.read_csv(data_dir / MANIFEST_FILE)
    curves = load_histories(run_dir)
    missing = set(runs["sample"]) - set(curves)
    if missing:
        raise ValueError(f"{len(missing)} runs in local_edit_runs.csv have no exported history")

    times = {len(curves[s][0]) for s in runs["sample"]}
    if len(times) != 1:
        raise ValueError("Exported histories are not on one time grid")
    grid = curves[int(runs["sample"].iloc[0])][0]

    # Sampled-grid HIC, recomputed from the exported histories.
    order = runs["sample"].to_numpy()
    recorded = runs[["hic_true", "hic_pred"]].to_numpy()
    runs["hic_true"] = batched_hic(grid, np.stack([curves[s][1] for s in order]))
    runs["hic_pred"] = batched_hic(grid, np.stack([curves[s][2] for s in order]))
    recompute_error = float(np.abs(runs[["hic_true", "hic_pred"]].to_numpy() - recorded).max())

    # Full resolution: every edited run, and design 6 at each location.
    full = [load_full_resolution(data_dir, int(run)) for run in runs["source_run"]]
    sampling_error = max(float(np.abs(f[1][::stride][:len(grid)] - curves[s][1]).max())
                         for f, s in zip(full, order))
    grid_error = max(float(np.abs(f[0][::stride][:len(grid)] - grid).max()) for f in full)
    runs["hic_true_full"] = hic_full(full)

    base = manifest[manifest["design"] == BASE_DESIGN]
    base_full = {int(r.location): load_full_resolution(data_dir, int(r.run)) for r in base.itertuples()}
    locations = sorted(base_full)
    base_full_hic = dict(zip(locations, hic_full([base_full[l] for l in locations])))
    base_sampled_hic = dict(zip(locations, batched_hic(
        grid, np.stack([base_full[l][1][::stride][:len(grid)] for l in locations]))))
    base_check = float(np.max(np.abs(runs["location"].map(base_sampled_hic) - runs["hic_base"])))
    runs["hic_base_full"] = runs["location"].map(base_full_hic)

    for key in ("true", "pred", "sibling", "location_mean"):
        runs[f"hic_change_{key}_pct"] = percent_change(runs[f"hic_{key}"], runs["hic_base"])
    runs["hic_change_true_full_pct"] = percent_change(runs["hic_true_full"], runs["hic_base_full"])
    runs["hic_error_pct"] = percent_change(runs["hic_pred"], runs["hic_true"])
    runs["hic_error_vs_full_pct"] = percent_change(runs["hic_pred"], runs["hic_true_full"])

    checks = {
        "recomputed_hic_vs_local_edit_runs_max_abs": recompute_error,
        "sampled_truth_equals_full_resolution_every_nth_point_max_abs_g": sampling_error,
        "time_grid_max_abs_diff_s": grid_error,
        "base_sampled_hic_vs_local_edit_runs_max_abs": base_check,
        "time_subsample_stride": stride,
        "time_points": int(len(grid)),
        "time_step_ms": float(np.diff(grid).mean() * 1000.0),
    }
    return runs, checks


def build_report(run_dir, runs, checks):
    report = {
        "run_dir": str(run_dir),
        "source": "best-validation checkpoint histories (train/validation/test_acceleration_histories.csv)",
        "hic": "HIC15, exact search over every admissible window (deviator.metrics.hic.batched_hic)",
        "hic_change": "100 * (HIC / HIC_D6 - 1), design 6 at the same location; change R2 about zero (copy base = 0)",
        "scores": "deviator.metrics.scores (headline_scores, change_scores), as local_edit_metrics.json",
        "baselines": {
            "copy_base": "design 6's HIC at the same location (design-blind)",
            "sibling_copy": "HIC of the mean curve of training designs with the same edit site and sign (local_edit_runs.csv)",
            "location_mean": "HIC of the mean curve of the training designs at that location (local_edit_runs.csv)",
        },
        "checks": checks,
        "splits": {},
    }
    for split in SPLITS:
        rows = runs[runs["split"] == split]
        entry = summarize(rows)
        group = "class" if split == "train" else "role"
        entry[f"by_{group}"] = {key: summarize(g) for key, g in rows.groupby(group)}
        if split != "train":
            entry["by_design"] = {key: summarize(g) for key, g in rows.groupby("design")}
        report["splits"][split] = entry
    return report


# ----------------------------------------------------------------------- command


def print_report(report):
    print(f"\n{'split':<11}{'runs':>5} | {'HIC R2':>7} {'copy':>7} {'MAPE%':>6} {'w/in10%':>8} | "
          f"{'dHIC R2':>8} {'sibling':>8} {'MAE pts':>8} {'sib pts':>8} {'copy pts':>8} {'slope':>6}")
    for split, entry in report["splits"].items():
        h, c, base = entry["headline"], entry["effect"], entry["baselines"]["copy_base"]
        sibling = entry["baselines"].get("sibling_copy", {}).get("effect", {})
        print(f"{split:<11}{entry['runs']:>5} | {h['r2']:7.3f} {base['headline']['r2']:7.3f} "
              f"{h['mape_pct']:6.2f} {h['within_10_pct']:8.1f} | {c['change_r2']:8.3f} "
              f"{sibling.get('change_r2', float('nan')):8.3f} {c['change_mae_pct_points']:8.2f} "
              f"{sibling.get('change_mae_pct_points', float('nan')):8.2f} "
              f"{base['effect']['change_mae_pct_points']:8.2f} {c['change_slope']:6.2f}")
    print("\nChecks:", json.dumps(report["checks"], indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="HoodImpact_LocalEdits directory (auto-detected under Data/)")
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()
    data_dir = resolve_data_dir(run_dir, args.data_dir)

    runs, checks = build_results(run_dir, data_dir)
    report = build_report(run_dir, runs, checks)
    columns = ["split", "sample", "source_run", "design", "class", "site", "location", "role", "dist_to_edit_mm",
               "hic_true", "hic_pred", "hic_error_pct", "hic_true_full", "hic_error_vs_full_pct",
               "hic_base", "hic_base_full", "hic_sibling", "siblings", "hic_location_mean",
               "hic_change_true_pct", "hic_change_pred_pct", "hic_change_sibling_pct",
               "hic_change_location_mean_pct", "hic_change_true_full_pct",
               "effect_rms_true_g", "error_rms_g", "effect_r2"]
    runs[columns].to_csv(run_dir / "hic_results.csv", index=False)
    (run_dir / "hic_metrics.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print_report(report)
    print(f"\nWrote HIC exports to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
