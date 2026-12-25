"""Scores of a benchmark model (train_benchmark.py), with the formulas of scores.py.

Every run's curve is on the same 101 points. The reference y0 of a run is the base design's
true curve at the same load position (never a network input); the headline is the curve's
last value (B1 force at 1.5 mm, B3 temperature rise at 600 s, B4 force at 2 mm). Per split:

  curve, headline, effect   scores.score_runs (the same scores and names as the hood)
  baselines   copy_base (the base curve: no effect) and nearest_design (the true curve of the
              training design with the nearest mesh, at the same load position; runs at a load
              position no training design is solved at are left out of it, and the model is
              scored on the same runs beside it, "model_on_same_runs")
  siblings    per size sweep (one sibling set, one feature's size in five steps, all else fixed,
              at one load position): rank correlation of predicted and true headline changes and
              the range ratio predicted / true spread (sibling_sweeps; 0 = collapsed sweep)
"""
from __future__ import annotations

import numpy as np

from .scores import percent_change, score_baseline, score_runs


def headline(curves):
    """The headline of each run: the curve's last value."""
    return np.asarray(curves, np.float64)[:, -1]


def split_scores(y_true, y_pred, base, nearest=None):
    """Scores of one split. y_true, y_pred, base: (runs, points); nearest: (runs, points) or None,
    NaN rows where the nearest-design baseline has no curve."""
    y_true, y_pred, base = (np.asarray(a, np.float64) for a in (y_true, y_pred, base))
    out = {**score_runs(y_true, y_pred, base, headline),
           "baselines": {"copy_base": score_baseline(y_true, y_pred, base, base, headline)}}
    if nearest is not None:
        nearest = np.asarray(nearest, np.float64)
        have = np.isfinite(nearest).all(axis=1)
        if have.any():
            out["baselines"]["nearest_design"] = score_baseline(y_true, y_pred, base, nearest, headline, have)
    return out


def sibling_sweeps(set_ids, members, y_true, y_pred, base, levels=5, tolerance_pct=0.05):
    """How well the model orders and sizes the headline effect along each size sweep.

    A sweep is one sibling set at one load position (``set_ids``), its ``levels`` designs
    ordered by ``members``. Per sweep: the rank correlation of predicted and true headline
    effects, and the range ratio, predicted spread / true spread (1 = right size; 0 = the
    designs collapse onto one prediction: "where, not how deep"). A flat prediction has rank
    correlation NaN and range ratio 0, so it never passes as a good sweep.
    """
    t = percent_change(headline(y_true), headline(base))
    p = percent_change(headline(y_pred), headline(base))
    set_ids, members = np.asarray(set_ids), np.asarray(members)
    spearman, ratio, true_monotone = [], [], 0
    for key in np.unique(set_ids):
        rows = np.flatnonzero(set_ids == key)
        if len(np.unique(members[rows])) < levels:
            continue
        rows = rows[np.argsort(members[rows], kind="stable")]
        tt, pp = t[rows], p[rows]
        steps = np.diff(tt)
        true_monotone += bool(np.all(steps >= -tolerance_pct) or np.all(steps <= tolerance_pct))
        if np.ptp(tt) > 0:
            ratio.append(float(np.ptp(pp) / np.ptp(tt)))
        rt, rp = np.argsort(np.argsort(tt)), np.argsort(np.argsort(pp))
        spearman.append(float(np.corrcoef(rt, rp)[0, 1]) if np.ptp(pp) > 0 and np.ptp(tt) > 0 else float("nan"))
    sweeps = len(spearman)
    return {"sweeps": sweeps, "true_monotone_share": true_monotone / sweeps if sweeps else float("nan"),
            "mean_rank_correlation": float(np.nanmean(spearman)) if np.isfinite(spearman).any() else float("nan"),
            "flat_predicted_sweeps": int(np.sum(~np.isfinite(spearman))),
            "median_range_ratio": float(np.median(ratio)) if ratio else float("nan")}


def nearest_design_curves(bundle, train_designs, eval_runs):
    """Nearest-design baseline: for each (design, position index) in ``eval_runs`` the true curve of
    the training design with the nearest mesh (L2 over all node coordinates) that has a valid run
    at that position; NaN where none has."""
    train_designs = np.asarray(sorted(train_designs), np.int64)
    eval_designs = np.unique([d for d, _ in eval_runs])
    base = bundle.xyz[0].reshape(-1).astype(np.float32)
    train_u = bundle.xyz[train_designs].reshape(len(train_designs), -1) - base
    eval_u = bundle.xyz[eval_designs].reshape(len(eval_designs), -1) - base
    distance = (np.sum(eval_u ** 2, 1)[:, None] + np.sum(train_u ** 2, 1)[None, :] - 2 * eval_u @ train_u.T)
    order = np.argsort(distance, axis=1)
    row_of_eval = {int(d): i for i, d in enumerate(eval_designs)}
    curve_of = {}
    valid = bundle.run_valid
    for i in np.flatnonzero(valid):
        curve_of[(int(bundle.run_design[i]), int(bundle.run_position_index[i]))] = bundle.run_y[i]
    out = np.full((len(eval_runs), bundle.run_y.shape[1]), np.nan)
    for k, (design, position) in enumerate(eval_runs):
        for t in order[row_of_eval[int(design)]]:
            curve = curve_of.get((int(train_designs[t]), int(position)))
            if curve is not None:
                out[k] = curve
                break
    return out
