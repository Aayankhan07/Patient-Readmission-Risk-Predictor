"""Probability calibration and threshold selection.

A 30-day readmission model is used to *rank and triage* patients, so the two
things that matter at serving time are (a) that a predicted probability means
what it says and (b) that the decision threshold is chosen from an explicit
clinical trade-off instead of the scikit-learn default of 0.5.

Both artefacts are fitted on the **validation** split only and stored with the
model, so the test split stays untouched until the final report.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _as_probabilities(y_prob) -> np.ndarray:
    arr = np.asarray(y_prob, dtype=float)
    if arr.ndim > 1:
        arr = arr[:, 1]
    return np.clip(arr, 0.0, 1.0)


class ProbabilityCalibrator:
    """Wraps isotonic or Platt scaling behind a `predict` method."""

    def __init__(self, method: str = "isotonic") -> None:
        self.method = method
        self.model = None

    def fit(self, y_true, y_prob) -> ProbabilityCalibrator:
        y_true = np.asarray(y_true).astype(int)
        y_prob = _as_probabilities(y_prob)

        if self.method == "isotonic":
            calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            calibrator.fit(y_prob, y_true)
            self.model = calibrator
        elif self.method == "sigmoid":
            eps = 1e-6
            logits = np.log(np.clip(y_prob, eps, 1 - eps) / np.clip(1 - y_prob, eps, 1))
            calibrator = LogisticRegression(random_state=42)
            calibrator.fit(logits.reshape(-1, 1), y_true)
            self.model = calibrator
        elif self.method == "none":
            self.model = None
        else:
            msg = f"Unknown calibration method: {self.method}"
            raise ValueError(msg)
        return self

    def transform(self, y_prob) -> np.ndarray:
        y_prob = _as_probabilities(y_prob)
        if self.model is None:
            return y_prob
        if self.method == "isotonic":
            return np.clip(self.model.predict(y_prob), 0.0, 1.0)
        eps = 1e-6
        logits = np.log(np.clip(y_prob, eps, 1 - eps) / np.clip(1 - y_prob, eps, 1))
        return self.model.predict_proba(logits.reshape(-1, 1))[:, 1]

    # Convenience alias matching the estimator API used elsewhere in the repo.
    predict = transform


def calibration_metrics(y_true, y_prob_uncalibrated, y_prob_calibrated=None) -> dict:
    """Brier score and calibration slope/intercept (1.0 / 0.0 is ideal)."""
    from sklearn.linear_model import LogisticRegression as _LR

    y_true = np.asarray(y_true).astype(int)
    p = _as_probabilities(y_prob_uncalibrated)
    out = {"brier_score": float(brier_score_loss(y_true, p))}

    if y_prob_calibrated is not None:
        pc = _as_probabilities(y_prob_calibrated)
        out["brier_score_calibrated"] = float(brier_score_loss(y_true, pc))
    else:
        pc = p

    eps = 1e-6
    logits = np.log(np.clip(pc, eps, 1 - eps) / np.clip(1 - pc, eps, 1)).reshape(-1, 1)
    if len(np.unique(y_true)) == 2:
        slope_model = _LR(C=1e6, solver="lbfgs", max_iter=1000)
        slope_model.fit(logits, y_true)
        out["calibration_slope"] = float(slope_model.coef_[0][0])
        out["calibration_intercept"] = float(slope_model.intercept_[0])
    else:
        out["calibration_slope"] = float("nan")
        out["calibration_intercept"] = float("nan")
    return out


def select_threshold(
    y_true,
    y_prob,
    min_precision: float = 0.20,
    precision_lift: float = 2.0,
) -> dict:
    """Chooses the highest-recall threshold whose precision clears a floor.

    The floor is ``max(min_precision, precision_lift * prevalence)``. An absolute
    floor alone is not enough: on an 11% prevalence cohort, maximising F-beta
    without one simply flags every patient (F2 at 100% recall is already ~0.38),
    which is useless on a ward. Requiring the precision to be a multiple of the
    base rate makes the operating point interpretable: "twice as likely to be
    readmitted as a random patient".

    If the floor is unreachable, the best-F1 point is used and the response says
    so, rather than silently returning a threshold that flags everybody.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = _as_probabilities(y_prob)
    prevalence = float(y_true.mean()) if len(y_true) else 0.0
    floor = max(float(min_precision), float(precision_lift) * prevalence)

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # The final point of the PR curve has no corresponding threshold.
    precisions, recalls, thresholds = precisions[:-1], recalls[:-1], thresholds

    beta_sq = 4.0
    denominator = beta_sq * precisions + recalls
    fbeta = np.where(
        denominator > 0,
        (1 + beta_sq) * precisions * recalls / np.maximum(denominator, 1e-12),
        0.0,
    )

    feasible = precisions >= floor
    if feasible.any():
        idx = int(np.argmax(np.where(feasible, recalls, -1.0)))
        policy_satisfied = True
        policy = (
            f"maximise recall subject to precision >= {floor:.3f} "
            f"({precision_lift:g}x prevalence, floor {floor:.3f})"
        )
    else:
        idx = int(np.argmax(fbeta))
        policy_satisfied = False
        policy = (
            f"precision floor {floor:.3f} unreachable; best F2 used "
            "(not a validated operating point)"
        )

    threshold = float(thresholds[idx])
    return {
        "threshold": threshold,
        "policy": policy,
        "min_precision": float(min_precision),
        "precision_floor": floor,
        "precision_floor_reachable": bool(feasible.any()),
        "policy_satisfied": policy_satisfied,
        "fbeta": float(fbeta[idx]),
        "beta": 2.0,
        "precision": float(precision_score(y_true, (y_prob >= threshold).astype(int), zero_division=0)),
        "recall": float(recall_score(y_true, (y_prob >= threshold).astype(int), zero_division=0)),
        "f1": float(
            2
            * precision_score(y_true, (y_prob >= threshold).astype(int), zero_division=0)
            * recall_score(y_true, (y_prob >= threshold).astype(int), zero_division=0)
            / max(
                precision_score(y_true, (y_prob >= threshold).astype(int), zero_division=0)
                + recall_score(y_true, (y_prob >= threshold).astype(int), zero_division=0),
                1e-12,
            )
        ),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }
