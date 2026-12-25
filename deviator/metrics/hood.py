"""Edit-effect metrics of a model trained on the hood local-edit dataset, with the formulas of scores.py.

Every edited run is scored against design 6's true curve at the same impact location (the
reference y0; design 6 is the base the edits were made on). The headline of a run is its
HIC15 on the sampled grid: approximate, but computed the same way for the truth, the
prediction and every baseline (evaluate_hic.py gives the exact one). Per split, class and
held-out design:

  curve, headline, effect   scores.score_runs: the same scores and names as the benchmarks;
                            effect.windows_effect_r2 is the effect R2 in 0-5, 5-12 and 12 ms to
                            the end (the effect repeated at mirror twins with R2 0.95, 0.78, 0.50)
  baselines   from the edited training designs only, scored with the same formulas:
      copy_base      design 6's curve (no effect)
      sibling_copy   the mean true curve of the training designs with the same site (the same
                     edited beams), the same sign (shallower or deeper) and the same location
      location_mean  the mean true curve of the training designs at that location (knows the
                     location, ignores which edit it is)
    a baseline is scored on the runs it exists for, beside the model on those runs.

On the whole dataset the sibling copy scores effect R2 0.47, the mirror-twin repeatability
0.63, a perfect model about 0.8. When a run also trained on design 6
(``--train-on-base-design``), its own runs are not edits: they are left out of every score
above and reported as ``base_design_fit``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.hood import (
    BASE_DESIGN, BASE_DESIGN_ID, design_classes, design_name, load_manifest, sample_design, sample_location,
)
from ..utils import write_json
from .hic import batched_hic
from .scores import base_design_fit, percent_change, relative_l2, score_baseline, score_runs, skill_r2

REPORT_FILE = "local_edit_metrics.json"
RUNS_FILE = "local_edit_runs.csv"
WINDOWS_MS = ((0.0, 5.0), (5.0, 12.0), (12.0, None))
DEFINITION = ("effect R2 = 1 - sum((p - d)^2) / sum(d^2) over runs and sampled times, d = y - y_D6 (true), "
              "p = y_predicted - y_D6, design 6 at the same impact location: 0 = copying design 6, 1 = perfect "
              "(deviator.metrics.scores)")
# Baselines with a curve per run, and their per-run columns.
BASELINE_CURVES = {"sibling_copy": "curve_sibling", "location_mean": "curve_location_mean"}


def _window_masks(times):
    ms = 1e3 * np.asarray(times, dtype=np.float64)
    return [ms >= start if stop is None else (ms >= start) & (ms < stop) for start, stop in WINDOWS_MS]


def _curves(values, dataset, steps):
    return np.asarray(values, dtype=np.float64).reshape(len(dataset.samples), steps)


def _stack(rows, column, steps):
    """(runs, steps) of a curve column; NaN rows where a baseline has no curve."""
    return np.stack([c if isinstance(c, np.ndarray) else np.full(steps, np.nan) for c in rows[column]])


def local_edit_report(splits, base_curves, base_times, manifest_path):
    """Score ``splits`` = {name: (dataset, predictions, targets)}; "train" must be one of them.

    Returns (report dict, per-run DataFrame).
    """
    root = Path(manifest_path).parent
    manifest = load_manifest(manifest_path).set_index("sample")
    classes = design_classes(root)
    steps = len(base_times)
    for name, (dataset, _, _) in splits.items():
        if any(not np.array_equal(base_times, times) for times in dataset.times):
            raise ValueError(f"The {name} curves are not on design 6's sampled time grid")
    masks = _window_masks(base_times)

    def hic(curves):
        return batched_hic(base_times, np.atleast_2d(curves))

    # Baselines come from the edited training designs only, with or without design 6 in training.
    train_set, _, train_targets = splits["train"]
    train_design = np.array([sample_design(s) for s in train_set.samples])
    edited = train_design != BASE_DESIGN_ID
    train_curves = _curves(train_targets, train_set, steps)[edited]
    train_design = train_design[edited]
    train_location = np.array([sample_location(s) for s in train_set.samples])[edited]
    train_names = [design_name(d) for d in train_design]
    train_site = np.array([classes.loc[n, "site"] for n in train_names])
    train_sign = np.array([classes.loc[n, "sign"] for n in train_names])

    records, base_fits = [], {}
    for split, (dataset, predictions, targets) in splits.items():
        truth, predicted = _curves(targets, dataset, steps), _curves(predictions, dataset, steps)
        base_rows = [i for i, s in enumerate(dataset.samples) if sample_design(s) == BASE_DESIGN_ID]
        if base_rows:
            base_fits[split] = base_design_fit(truth[base_rows], predicted[base_rows], hic)
        for index, sample in enumerate(dataset.samples):
            design, location = sample_design(sample), sample_location(sample)
            if design == BASE_DESIGN_ID:
                continue
            name, row = design_name(design), manifest.loc[int(sample)]
            if location not in base_curves:
                raise ValueError(f"No design-6 curve at location {location}")
            base = np.asarray(base_curves[location], np.float64)
            d, p = truth[index] - base, predicted[index] - base
            info = classes.loc[name]
            others = (train_location == location) & (train_design != design)
            siblings = others & (train_site == info["site"]) & (train_sign == info["sign"])
            sibling = train_curves[siblings].mean(axis=0) if siblings.any() else None
            records.append({
                "split": split, "sample": int(sample), "source_run": int(row["run"]), "design": name,
                "location": location, "role": row["role"], "dist_to_edit_mm": row.get("dist_to_edit_mm"),
                "class": info["class"], "site": info["site"],
                "effect_r2": skill_r2(d, p),
                "relative_l2": float(relative_l2(truth[index], predicted[index])[0]),
                "copy_base_relative_l2": float(relative_l2(truth[index], base)[0]),
                "effect_rms_true_g": float(np.sqrt(np.mean(d ** 2))),
                "effect_rms_pred_g": float(np.sqrt(np.mean(p ** 2))),
                "error_rms_g": float(np.sqrt(np.mean((p - d) ** 2))),
                "siblings": int(siblings.sum()),
                "sibling_effect_r2": None if sibling is None else skill_r2(d, sibling - base),
                "curve_truth": truth[index], "curve_pred": predicted[index], "curve_base": base,
                "curve_sibling": sibling,
                "curve_location_mean": train_curves[others].mean(axis=0) if others.any() else None,
            })
    frame = pd.DataFrame(records)

    # Per-run HIC15 on the sampled grid (the CSV's columns; the summaries recompute it the same way).
    for key, column in (("true", "curve_truth"), ("pred", "curve_pred"), ("base", "curve_base"),
                        ("sibling", "curve_sibling"), ("location_mean", "curve_location_mean")):
        have = frame[column].map(lambda c: isinstance(c, np.ndarray)).to_numpy()
        frame[f"hic_{key}"] = np.nan
        if have.any():
            frame.loc[have, f"hic_{key}"] = hic(np.stack(frame.loc[have, column].to_list()))
    for key in ("true", "pred", "sibling", "location_mean"):
        frame[f"hic_change_{key}_pct"] = percent_change(frame[f"hic_{key}"], frame["hic_base"])

    def summarize(rows):
        true, pred, base = (_stack(rows, c, steps) for c in ("curve_truth", "curve_pred", "curve_base"))
        baselines = {"copy_base": score_baseline(true, pred, base, base, hic, windows=masks)}
        for name, column in BASELINE_CURVES.items():
            curves = _stack(rows, column, steps)
            have = np.isfinite(curves).all(axis=1)
            if have.any():
                baselines[name] = score_baseline(true, pred, base, curves, hic, have, windows=masks)
        return {**score_runs(true, pred, base, hic, windows=masks),
                "designs": sorted(rows["design"].unique(), key=lambda n: int(n[1:])), "baselines": baselines}

    report = {"metric": "edit-effect R2 against design 6 (deviator.metrics.scores)", "definition": DEFINITION,
              "base_design": BASE_DESIGN, "headline": "HIC15 on the sampled grid",
              "base_use": ("reference; also a training design, left out of the edit scores and baselines"
                           if base_fits else "reference only; never trained on"),
              "windows_ms": [[a, b] for a, b in WINDOWS_MS],
              "time_points": steps, "splits": {}}
    for split in splits:
        rows = frame[frame["split"] == split]
        entry = summarize(rows)
        if split in base_fits:
            entry["base_design_fit"] = base_fits[split]
        entry["by_class"] = {cls: summarize(group) for cls, group in rows.groupby("class")}
        if split != "train":
            entry["by_design"] = {name: summarize(group) for name, group in rows.groupby("design")}
        report["splits"][split] = entry
    runs = frame.drop(columns=[c for c in frame.columns if c.startswith("curve_")])
    return report, runs


def write_local_edit_report(directory, report, runs):
    directory = Path(directory)
    write_json(directory / REPORT_FILE, report)
    runs.to_csv(directory / RUNS_FILE, index=False)
