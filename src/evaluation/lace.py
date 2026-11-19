"""LACE index as a bedside baseline (P2 item 16).

LACE (van Walraven et al., 2010) is a widely used readmission score that needs
only information available at discharge. Comparing the model against it answers
the only question a clinician actually asks: *is this better than what we
already do?*

Scoring, with the substitutions this dataset forces:

* **L** — length of stay: 1 day → 1, 2 → 2, 3 → 3, 4–6 → 4, 7–13 → 5, ≥14 → 7.
* **A** — acuity: emergency or urgent admission → 3, otherwise 0.
* **C** — comorbidity: the published score uses the Charlson index. This
  dataset has no diagnosis-level Charlson weights, so ``number_diagnoses`` is
  used as a documented proxy (1→1, 2→2, 3→3, 4→4, ≥5→5).
* **E** — emergency department visits in the prior 6 months: any → 4.

The score therefore compresses the original's comorbidity term. It is a
reasonable *reference point*, not a validated LACE implementation, and the
report says so.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LACE_HIGH_RISK = 10


def _length_of_stay_points(days: pd.Series) -> pd.Series:
    return pd.cut(
        days.astype(float),
        bins=[-1, 1, 2, 3, 6, 13, np.inf],
        labels=[1, 2, 3, 4, 5, 7],
    ).astype(float)


def _acuity_points(admission_type: pd.Series) -> pd.Series:
    # 1 = emergency, 2 = urgent (the dataset's own coding).
    return admission_type.isin([1, 2]).astype(float) * 3


def _comorbidity_points(number_diagnoses: pd.Series) -> pd.Series:
    values = number_diagnoses.astype(float)
    return np.clip(values, 0, 5)


def _emergency_points(number_emergency: pd.Series) -> pd.Series:
    return (number_emergency.astype(float) > 0).astype(float) * 4


def compute_lace(df: pd.DataFrame) -> np.ndarray:
    """Returns the LACE score for every row of a cohort frame."""
    required = {
        "time_in_hospital",
        "admission_type_id",
        "number_diagnoses",
        "number_emergency",
    }
    missing = required.difference(df.columns)
    if missing:
        msg = f"LACE needs columns: {', '.join(sorted(missing))}"
        raise KeyError(msg)

    score = (
        _length_of_stay_points(df["time_in_hospital"])
        + _acuity_points(df["admission_type_id"])
        + _comorbidity_points(df["number_diagnoses"])
        + _emergency_points(df["number_emergency"])
    )
    return score.to_numpy(dtype=float)


def lace_report(df: pd.DataFrame, y_true) -> dict:
    """Metrics for LACE used as a risk score at the published 10-point cutoff."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    scores = compute_lace(df)
    y = np.asarray(y_true).astype(int)
    predicted = (scores >= LACE_HIGH_RISK).astype(int)

    tp = int(((predicted == 1) & (y == 1)).sum())
    fp = int(((predicted == 1) & (y == 0)).sum())
    fn = int(((predicted == 0) & (y == 1)).sum())

    return {
        "score": "LACE (comorbidity proxy: number_diagnoses)",
        "high_risk_cutoff": LACE_HIGH_RISK,
        "n": int(len(y)),
        "positives": int(y.sum()),
        "roc_auc": float(roc_auc_score(y, scores)) if y.min() != y.max() else None,
        "pr_auc": float(average_precision_score(y, scores)) if y.min() != y.max() else None,
        "recall_at_cutoff": float(tp / (tp + fn)) if (tp + fn) else None,
        "precision_at_cutoff": float(tp / (tp + fp)) if (tp + fp) else None,
        "flagged_rate": float(predicted.mean()),
        "mean_score": float(scores.mean()),
        "substitutions": [
            "Comorbidity uses number_diagnoses instead of Charlson weights.",
            "Acuity treats admission_type_id 1 and 2 as emergency/urgent.",
        ],
    }
