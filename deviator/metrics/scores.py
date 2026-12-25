"""The score formulas, shared by the hood (hood.py) and the benchmarks (benchmarks.py): both
report the same quantities, under the same names, in the same layout.

Per run: y is the true curve, ŷ the prediction and y0 the base design's true curve at the
same load point (design 6 for the hood; the reference, never a network input). The true
edit effect is d = y - y0, the predicted one d̂ = ŷ - y0. Sums run over every run and point
of a split. Every baseline is scored with the same formulas as the model.

  curve     rmse, mae      of ŷ - y, in the response's units
            r2             1 - Σ(ŷ - y)² / Σ(y - ȳ)²
            relative_l2    mean over runs of ||ŷ - y||₂ / ||y||₂
  headline  one number per run, h: HIC15 (hood), the curve's last value (benchmarks)
            r2, mae        as above, of ĥ against h
            mape_pct       100 · mean |ĥ - h| / |h|
  effect    effect_r2      1 - Σ(d̂ - d)² / Σd²: 0 = copying the base, 1 = perfect
            the headline's change from the base, c = 100 (h / h0 - 1), ĉ = 100 (ĥ / h0 - 1):
            change_r2              1 - Σ(ĉ - c)² / Σc²
            change_mae_pct_points  mean |ĉ - c|
            change_slope           Σ c ĉ / Σ c²: 1 = right size, < 1 = effects shrunk
            windows_effect_r2      effect_r2 within time windows (the hood's 0-5, 5-12, 12+ ms)

A split's entry is {"runs", "curve", "headline", "effect", "baselines": {name: entry}}; a
baseline scored on fewer runs than the model also holds the model on those runs
("model_on_same_runs").
"""
from __future__ import annotations

import numpy as np

BREAKDOWNS = ("by_class", "by_design")  # left out of the logged values


def _arrays(*values):
    return tuple(np.asarray(v, np.float64) for v in values)


def r2(true, pred):
    """1 - Σ(pred - true)² / Σ(true - mean)² over all values; NaN if the truth is constant."""
    true, pred = _arrays(true, pred)
    total = np.sum((true - true.mean()) ** 2)
    return float(1.0 - np.sum((pred - true) ** 2) / total) if total > 0 else float("nan")


def skill_r2(true, pred):
    """1 - Σ(pred - true)² / Σtrue² over all values (R2 about zero: predicting 0 scores 0); NaN for a zero truth."""
    true, pred = _arrays(true, pred)
    total = np.sum(true ** 2)
    return float(1.0 - np.sum((pred - true) ** 2) / total) if total > 0 else float("nan")


def relative_l2(true, pred):
    """Per-run relative L2 error ||pred - true||₂ / ||true||₂ over each row's points, (runs,); NaN for a zero row."""
    true, pred = (np.atleast_2d(a) for a in _arrays(true, pred))
    norm = np.linalg.norm(true, axis=-1)
    return np.divide(np.linalg.norm(pred - true, axis=-1), norm, out=np.full_like(norm, np.nan), where=norm > 0)


def _nanmean(values):
    values = np.asarray(values, np.float64)
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def percent_change(value, base):
    """100 (value / base - 1), elementwise."""
    value, base = _arrays(value, base)
    return 100.0 * (value / base - 1.0)


def curve_scores(true, pred):
    true, pred = _arrays(true, pred)
    error = pred - true
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "r2": r2(true, pred), "relative_l2": _nanmean(relative_l2(true, pred))}


def headline_scores(true, pred):
    true, pred = _arrays(true, pred)
    error = pred - true
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.abs(error) / np.abs(true)
    return {"r2": r2(true, pred), "mae": float(np.mean(np.abs(error))),
            "mape_pct": 100.0 * _nanmean(np.where(np.isfinite(relative), relative, np.nan))}


def change_scores(true_change, pred_change):
    true_change, pred_change = _arrays(true_change, pred_change)
    signal = np.sum(true_change ** 2)
    return {"change_r2": skill_r2(true_change, pred_change),
            "change_mae_pct_points": float(np.mean(np.abs(pred_change - true_change))),
            "change_slope": float(np.sum(true_change * pred_change) / signal) if signal > 0 else float("nan")}


def score_runs(true, pred, base, headline, windows=None):
    """{"runs", "curve", "headline", "effect"} of ``pred`` against ``true`` (runs, points).

    ``base``: the base design's true curves at the same load points; ``headline``: maps curves
    (runs, points) to one number per run; ``windows``: optional point masks for windows_effect_r2.
    """
    true, pred, base = _arrays(true, pred, base)
    h_true, h_pred, h_base = headline(true), headline(pred), headline(base)
    effect = {"effect_r2": skill_r2(true - base, pred - base),
              **change_scores(percent_change(h_true, h_base), percent_change(h_pred, h_base))}
    if windows is not None:
        effect["windows_effect_r2"] = [skill_r2((true - base)[:, m], (pred - base)[:, m]) for m in windows]
    return {"runs": int(len(true)), "curve": curve_scores(true, pred),
            "headline": headline_scores(h_true, h_pred), "effect": effect}


def score_baseline(true, pred, base, baseline, headline, available=None, windows=None):
    """A baseline's entry: ``score_runs`` of its curves ``baseline``; with ``available`` (a mask of the
    runs it has a curve for) also the model on those runs, as "model_on_same_runs"."""
    if available is None:
        return score_runs(true, baseline, base, headline, windows)
    true, pred, base, baseline = (a[available] for a in _arrays(true, pred, base, baseline))
    return {**score_runs(true, baseline, base, headline, windows),
            "model_on_same_runs": score_runs(true, pred, base, headline, windows)}


def base_design_fit(true, pred, headline):
    """Fit of the base design's own runs (training runs with --train-on-base-design; no edit to score)."""
    true, pred = _arrays(true, pred)
    return {"runs": int(len(true)), "curve": curve_scores(true, pred),
            "headline": headline_scores(headline(true), headline(pred))}


def _flatten(value, key, out):
    if isinstance(value, dict):
        for name, item in value.items():
            _flatten(item, f"{key}/{name}", out)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value, start=1):
            _flatten(item, f"{key}_{index}", out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
        out[key] = float(value)


def log_values(splits, prefix=""):
    """{"<prefix><split>/<group>/<key>": value} of every split's scores, baselines (<split>/baselines/
    <name>/...) and extras (base_design_fit, the benchmarks' seen/unseen positions and sibling
    sweeps); not the per-class or per-design breakdowns. Finite numbers only."""
    out = {}
    for split, entry in splits.items():
        for group, value in entry.items():
            if group not in BREAKDOWNS:
                _flatten(value, f"{prefix}{split}/{group}", out)
    return out


def summary_line(name, entry, data_baseline, headline_name):
    """One log line of a split: curve, effect and headline change, with copying the base and the
    data baseline ``data_baseline`` (beside the model on its runs) for scale."""
    curve, effect, copy = entry["curve"], entry["effect"], entry["baselines"]["copy_base"]
    text = (f"{name} ({entry['runs']} runs): curve R2 {curve['r2']:.4f}, relative L2 {curve['relative_l2']:.4f} "
            f"(copy base {copy['curve']['relative_l2']:.4f}) | effect R2 {effect['effect_r2']:.3f}")
    data = entry["baselines"].get(data_baseline)
    if data is not None:
        text += (f" ({data_baseline} {data['effect']['effect_r2']:.3f} vs model "
                 f"{data['model_on_same_runs']['effect']['effect_r2']:.3f} on its {data['runs']} runs)")
    return (text + f" | {headline_name} change MAE {effect['change_mae_pct_points']:.2f} pct points "
            f"(copy base {copy['effect']['change_mae_pct_points']:.2f}), slope {effect['change_slope']:.2f}")
