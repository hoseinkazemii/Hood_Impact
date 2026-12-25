"""The score formulas shared by the hood and the benchmarks (deviator.metrics.scores)."""
import numpy as np
import pytest

from deviator.metrics.scores import curve_scores, log_values, relative_l2, score_baseline, score_runs


def last(curves):
    return np.asarray(curves)[:, -1]


def test_relative_l2_is_per_run():
    true = np.array([[3.0, 4.0], [1.0, 0.0], [0.0, 0.0]])
    pred = np.array([[3.0, 4.5], [2.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(relative_l2(true, pred)[:2], [0.1, 1.0])
    assert np.isnan(relative_l2(true, pred)[2])  # a zero curve has no relative error
    assert curve_scores(true, pred)["relative_l2"] == pytest.approx(0.55)  # the mean over runs, not pooled


def test_effect_and_change_formulas():
    rng = np.random.default_rng(0)
    base = 1 + rng.random((6, 20))
    true = base + 0.3 * rng.standard_normal((6, 20))
    pred = base + 0.5 * (true - base)  # every effect at half its size
    entry = score_runs(true, pred, base, last, windows=[np.arange(20) < 10, np.arange(20) >= 10])
    d, p = true - base, pred - base
    assert entry["effect"]["effect_r2"] == pytest.approx(1 - np.sum((p - d) ** 2) / np.sum(d ** 2))
    c = 100 * (true[:, -1] / base[:, -1] - 1)
    c_pred = 100 * (pred[:, -1] / base[:, -1] - 1)
    assert entry["effect"]["change_r2"] == pytest.approx(1 - np.sum((c_pred - c) ** 2) / np.sum(c ** 2))
    assert entry["effect"]["change_mae_pct_points"] == pytest.approx(np.mean(np.abs(c_pred - c)))
    assert entry["effect"]["change_slope"] == pytest.approx(0.5)
    assert len(entry["effect"]["windows_effect_r2"]) == 2
    # Copying the base predicts no effect: every effect score is 0.
    copy = score_runs(true, base, base, last)["effect"]
    assert [copy[k] for k in ("effect_r2", "change_r2", "change_slope")] == pytest.approx([0, 0, 0])


def test_baseline_beside_the_model_on_its_runs():
    base = np.ones((4, 5))
    true = base * np.array([[1.2], [0.8], [1.1], [0.9]])
    baseline = np.where(np.arange(4)[:, None] < 2, true, np.nan)  # exact, but only on runs 0 and 1
    entry = score_baseline(true, base, base, baseline, last, available=np.isfinite(baseline).all(axis=1))
    assert entry["runs"] == entry["model_on_same_runs"]["runs"] == 2
    assert entry["effect"]["effect_r2"] == pytest.approx(1.0)
    assert entry["model_on_same_runs"]["effect"]["effect_r2"] == pytest.approx(0.0)


def test_log_values_flatten_scores_and_baselines_but_not_breakdowns():
    base = np.ones((3, 4))
    true = base * np.array([[1.2], [0.8], [1.1]])
    entry = {**score_runs(true, true, base, last, windows=[np.arange(4) < 2]),
             "baselines": {"copy_base": score_runs(true, base, base, last)}, "by_class": {"x": {"runs": 3}}}
    values = log_values({"test": entry}, prefix="best/")
    assert values["best/test/effect/effect_r2"] == pytest.approx(1.0)
    assert values["best/test/effect/windows_effect_r2_1"] == pytest.approx(1.0)
    assert values["best/test/baselines/copy_base/effect/effect_r2"] == pytest.approx(0.0)
    assert not any("by_class" in key for key in values)
