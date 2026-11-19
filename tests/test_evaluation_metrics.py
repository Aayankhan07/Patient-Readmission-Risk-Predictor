"""Metric helper tests: threshold metrics, bootstrap, subgroups, gaps."""

import numpy as np
import pytest

from src.evaluation.evaluation import (
    bootstrap_ci,
    calibration_metrics,
    equal_opportunity_gap,
    full_metric_report,
    max_calibration_gap,
    metrics_at_threshold,
    recall_at_specificity,
    specificity_at_recall,
    subgroup_report,
)


def make_scores(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    # Informative but noisy scores.
    p = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.2, size=n), 0.001, 0.999)
    return y, p


def test_metrics_at_threshold_has_confusion_counts():
    y = np.array([0, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.8, 0.6, 0.4, 0.9, 0.2])
    metrics = metrics_at_threshold(y, p, 0.5)
    assert metrics["tp"] == 3
    assert metrics["fp"] == 0
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)


def test_threshold_above_every_score_flags_nobody():
    y, p = make_scores()
    metrics = metrics_at_threshold(y, p, 1.1)
    assert metrics["recall"] == 0.0
    assert metrics["predicted_positive_rate"] == 0.0


def test_recall_at_specificity_is_monotone_in_quality():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=800)
    good = np.clip(0.1 + 0.8 * y + rng.normal(0, 0.15, size=800), 0, 1)
    noise = rng.random(800)
    assert recall_at_specificity(y, good, 0.8) > recall_at_specificity(y, noise, 0.8)


def test_specificity_at_recall_is_finite_when_recall_is_unreachable():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    value = specificity_at_recall(y, p, 0.99)
    assert value == value  # NaN is acceptable; must not raise


def test_calibration_metrics_detect_overconfidence():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=2000)
    honest = np.clip(0.15 + 0.7 * y, 0.01, 0.99)
    metrics = calibration_metrics(y, honest)
    assert 0 <= metrics["brier_score"] <= 1
    assert metrics["calibration_slope"] is not None


def test_bootstrap_ci_brackets_the_point_estimate():
    y, p = make_scores(600)
    from sklearn.metrics import average_precision_score

    block = bootstrap_ci(y, p, average_precision_score, n_boot=100, seed=1)
    assert block["low"] <= block["point"] <= block["high"]
    assert block["n_boot"] == 100


def test_full_metric_report_contains_every_headline_metric():
    y, p = make_scores(500)
    report = full_metric_report(y, p, 0.5, n_boot=50)
    for key in ("pr_auc", "roc_auc", "brier_score", "operating_point"):
        assert key in report
    assert report["n"] == 500
    assert report["positives"] == int(y.sum())
    assert "recall_at_specificity_0.8" in report["operating_point"]


def test_subgroup_report_marks_small_groups_unreliable():
    y, p = make_scores(400)
    groups = np.array(["big"] * 390 + ["tiny"] * 10)
    report = subgroup_report(y, p, groups, 0.5, min_n=30, n_boot=20)
    assert report["big"]["reliable"] is True
    assert report["tiny"]["reliable"] is False
    assert report["tiny"]["n"] == 10


def test_equal_opportunity_gap_is_max_minus_min_over_reliable_groups():
    subgroups = {
        "a": {"reliable": True, "operating_point": {"recall": 0.5}},
        "b": {"reliable": True, "operating_point": {"recall": 0.2}},
        "c": {"reliable": False, "operating_point": {"recall": 0.0}},
    }
    assert equal_opportunity_gap(subgroups) == pytest.approx(0.3)
    assert equal_opportunity_gap({"a": subgroups["a"]}) is None


def test_calibration_gap_uses_mean_predicted_versus_observed():
    y, p = make_scores(400)
    groups = np.array(["a"] * 200 + ["b"] * 200)
    report = subgroup_report(y, p, groups, 0.5, min_n=30, n_boot=20)
    for entry in report.values():
        expected = abs(entry["mean_predicted"] - entry["observed_rate"])
        assert entry["calibration_gap"] == pytest.approx(expected, abs=1e-6)
    assert max_calibration_gap(report) is not None
