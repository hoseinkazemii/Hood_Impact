"""Scores of a benchmark model (train_benchmark_history.py): curves, edit effects, baselines.

Every run's curve is on the same 101 points. A run's edit effect is its curve minus the base
design's true curve at the same load position (the reference, never a network input); the
predicted effect is the predicted curve minus that same base curve. Per split:

  curve      RMSE, MAE, R2 over all points; RMSE relative to the RMS of the true curves
  headline   the curve's last value (B1 force at 1.5 mm, B3 temperature rise at 600 s, B4 force
             at 2 mm): MAE and mean absolute % error
  effect     R2 of the effect curves (all points pooled, as the hood's difference R2); the
             headline effect in % of the base (true, predicted): MAE in % points, correlation,
             and slope of predicted on true (1 = right size, < 1 = effects shrunk)
  baselines  on the same runs: copy_base (no effect: the base curve) and nearest_design (the
             true curve of the training design with the nearest mesh, at the same load position;
             runs at a load position no training design is solved at are left out of it, and the
             model is scored on the same runs beside it)
  siblings   per size sweep (one sibling set, one feature's size in five steps, all else fixed,
             at one load position): rank correlation of predicted and true headline effects and
             the range ratio predicted / true spread (sibling_sweeps; 0 = collapsed sweep)
"""
from __future__ import annotations

import numpy as np


def r2(true, pred):
    true, pred = np.asarray(true, np.float64).ravel(), np.asarray(pred, np.float64).ravel()
    total = np.sum((true - true.mean()) ** 2)
    return float(1.0 - np.sum((true - pred) ** 2) / total) if total > 0 else float("nan")


def headline_effect_pct(curves, base):
    """100 * (last value / base's last value - 1) per run."""
    return 100.0 * (np.asarray(curves)[:, -1] / np.asarray(base)[:, -1] - 1.0)


def effect_scores(y_true, y_pred, base):
    """Effect R2 and headline-effect statistics of predictions ``y_pred`` against ``y_true``."""
    true_effect, pred_effect = y_true - base, y_pred - base
    t, p = headline_effect_pct(y_true, base), headline_effect_pct(y_pred, base)
    slope = float(np.sum(t * p) / np.sum(t * t)) if np.sum(t * t) > 0 else float("nan")
    corr = float(np.corrcoef(t, p)[0, 1]) if len(t) > 1 and np.std(t) > 0 and np.std(p) > 0 else float("nan")
    return {"effect_r2": r2(true_effect, pred_effect),
            "headline_effect_mae_pct_points": float(np.mean(np.abs(p - t))),
            "headline_effect_slope": slope, "headline_effect_corr": corr,
            "median_abs_true_headline_effect_pct": float(np.median(np.abs(t)))}


def split_scores(y_true, y_pred, base, nearest=None):
    """Scores of one split. y_true, y_pred, base: (runs, points); nearest: (runs, points) or None,
    NaN rows where the nearest-design baseline has no curve."""
    y_true, y_pred, base = (np.asarray(a, np.float64) for a in (y_true, y_pred, base))
    error = y_pred - y_true
    out = {
        "runs": int(len(y_true)),
        "curve": {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
                  "r2": r2(y_true, y_pred),
                  "relative_rmse": float(np.sqrt(np.mean(error ** 2) / np.mean(y_true ** 2)))},
        "headline": {"mae": float(np.mean(np.abs(error[:, -1]))),
                     "mape_pct": float(np.mean(np.abs(error[:, -1] / y_true[:, -1]))) * 100},
        "effect": effect_scores(y_true, y_pred, base),
        "baselines": {"copy_base": effect_scores(y_true, base, base) | {"curve_r2": r2(y_true, base)}},
    }
    if nearest is not None:
        have = np.isfinite(np.asarray(nearest, np.float64)).all(axis=1)
        if have.any():
            nn = np.asarray(nearest, np.float64)[have]
            out["baselines"]["nearest_design"] = {
                "runs": int(have.sum()), "curve_r2": r2(y_true[have], nn),
                **effect_scores(y_true[have], nn, base[have]),
                "model_on_same_runs": {"curve_r2": r2(y_true[have], y_pred[have]),
                                       **effect_scores(y_true[have], y_pred[have], base[have])}}
    return out


def sibling_sweeps(set_ids, members, y_true, y_pred, base, levels=5, tolerance_pct=0.05):
    """How well the model orders and sizes the headline effect along each size sweep.

    A sweep is one sibling set at one load position (``set_ids``), its ``levels`` designs
    ordered by ``members``. Per sweep: the rank correlation of predicted and true headline
    effects, and the range ratio, predicted spread / true spread (1 = right size; 0 = the
    designs collapse onto one prediction: "where, not how deep"). A flat prediction has rank
    correlation NaN and range ratio 0, so it never passes as a good sweep.
    """
    t, p = headline_effect_pct(y_true, base), headline_effect_pct(y_pred, base)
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
