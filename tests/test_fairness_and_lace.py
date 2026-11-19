"""Fairness gate and LACE baseline tests."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.fairness_gate import evaluate_gate, evaluate_report_gate
from src.evaluation.lace import LACE_HIGH_RISK, compute_lace, lace_report


def subgroups(eo_gap, calibration_gap, reliable=True):
    return {
        "race": {
            "equal_opportunity_gap": eo_gap,
            "max_calibration_gap": calibration_gap,
            "groups": {
                "a": {"reliable": reliable, "calibration_gap": calibration_gap},
                "b": {"reliable": reliable, "calibration_gap": calibration_gap / 2},
            },
        },
    }


def test_gate_passes_within_tolerance():
    result = evaluate_gate(subgroups(0.10, 0.02), max_eo_gap=0.25, max_calibration_gap=0.10)
    assert result.passed is True
    assert result.failures == []
    assert result.max_eo_gap == pytest.approx(0.10)


def test_gate_fails_on_recall_gap():
    result = evaluate_gate(subgroups(0.40, 0.02), max_eo_gap=0.25, max_calibration_gap=0.10)
    assert result.passed is False
    assert any("equal-opportunity" in failure for failure in result.failures)


def test_gate_fails_on_calibration_gap():
    result = evaluate_gate(subgroups(0.05, 0.30), max_eo_gap=0.25, max_calibration_gap=0.10)
    assert result.passed is False
    assert any("calibration" in failure for failure in result.failures)


def test_gate_ignores_unreliable_groups():
    result = evaluate_gate(subgroups(0.0, 0.0, reliable=False))
    assert result.passed is True
    assert result.max_calibration_gap is None


def test_report_gate_requires_the_model_in_the_report():
    report = {"models": {"logistic_regression": {"holdout_subgroups": subgroups(0.1, 0.01)}}}
    assert evaluate_report_gate(report, "logistic_regression").passed is True
    with pytest.raises(KeyError):
        evaluate_report_gate(report, "xgboost")


def lace_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "time_in_hospital": rng.integers(1, 14, size=n),
            "admission_type_id": rng.choice([1, 2, 3, 5], size=n),
            "number_diagnoses": rng.integers(1, 9, size=n),
            "number_emergency": rng.integers(0, 3, size=n),
        },
    )


def test_lace_scores_are_bounded_and_additive():
    frame = lace_frame()
    scores = compute_lace(frame)
    assert len(scores) == len(frame)
    # L min 1, C min 1 → the score is at least 2 and at most 19.
    assert scores.min() >= 2
    assert scores.max() <= 19


def test_lace_rewards_longer_stays_and_prior_ed_visits():
    frame = pd.DataFrame(
        {
            "time_in_hospital": [1, 14],
            "admission_type_id": [3, 1],
            "number_diagnoses": [1, 9],
            "number_emergency": [0, 2],
        },
    )
    scores = compute_lace(frame)
    assert scores[1] > scores[0]


def test_lace_requires_its_columns():
    with pytest.raises(KeyError):
        compute_lace(pd.DataFrame({"time_in_hospital": [3]}))


def test_lace_report_reports_auc_and_cutoff_metrics():
    frame = lace_frame(400)
    rng = np.random.default_rng(1)
    y = (rng.random(len(frame)) < 0.2).astype(int)
    report = lace_report(frame, y)
    assert report["n"] == len(frame)
    assert report["high_risk_cutoff"] == LACE_HIGH_RISK
    assert report["roc_auc"] is None or 0 <= report["roc_auc"] <= 1
    assert len(report["substitutions"]) >= 1
