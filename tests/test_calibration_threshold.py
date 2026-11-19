"""Calibration and threshold policy tests."""

import numpy as np

from src.models.calibration import ProbabilityCalibrator, select_threshold


def synthetic(n=4000, seed=0, prevalence=0.15):
    """15% positives by default: the floor is 2 x prevalence, so it is reachable."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    raw = np.clip(0.05 + 0.45 * y + rng.normal(0, 0.10, size=n), 0.001, 0.999)
    return y, raw


def test_sigmoid_calibration_is_monotone():
    y, raw = synthetic()
    calibrator = ProbabilityCalibrator("sigmoid").fit(y, raw)
    grid = np.linspace(0, 1, 50)
    out = calibrator.transform(grid)
    assert np.all(np.diff(out) >= -1e-9)
    assert out.min() >= 0 and out.max() <= 1


def test_none_calibration_returns_input_unchanged():
    calibrator = ProbabilityCalibrator("none")
    values = np.array([0.2, 0.5])
    assert np.allclose(calibrator.transform(values), values)


def test_transform_before_fit_returns_input():
    calibrator = ProbabilityCalibrator("sigmoid")
    values = np.array([0.3, 0.7])
    assert np.allclose(calibrator.transform(values), values)


def test_threshold_satisfies_precision_floor_when_reachable():
    y, raw = synthetic()
    info = select_threshold(y, raw, min_precision=0.2, precision_lift=2.0)
    assert info["policy_satisfied"] is True
    assert info["precision"] >= info["precision_floor"] - 1e-9
    assert info["threshold"] > 0


def test_threshold_falls_back_when_floor_is_unreachable():
    # Anti-informative scores: positives sit at the bottom, so precision stays
    # near the base rate and a 0.99 floor can never be met.
    y = np.array([0] * 95 + [1] * 5)
    p = np.concatenate([np.linspace(0.5, 1.0, 95), np.linspace(0.0, 0.1, 5)])
    info = select_threshold(y, p, min_precision=0.99, precision_lift=5.0)
    assert info["precision_floor_reachable"] is False
    assert info["policy_satisfied"] is False
    assert 0 <= info["threshold"] <= 1


def test_threshold_selection_is_deterministic():
    y, raw = synthetic()
    first = select_threshold(y, raw, min_precision=0.2, precision_lift=2.0)
    second = select_threshold(y, raw, min_precision=0.2, precision_lift=2.0)
    assert first["threshold"] == second["threshold"]


def test_all_negative_labels_do_not_crash():
    y = np.zeros(200, dtype=int)
    p = np.linspace(0, 1, 200)
    info = select_threshold(y, p, min_precision=0.2, precision_lift=2.0)
    assert "threshold" in info
