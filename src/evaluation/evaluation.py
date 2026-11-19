"""Evaluation primitives: uncertainty, operating points and subgroup slices.

These are deliberately separate from :mod:`src.evaluation.metrics`, which is the
lightweight helper used at training time. Everything here is meant for the
evidence report in ``reports/``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.data.preprocessor import ReadmissionPreprocessor
from src.models.calibration import calibration_metrics


def _as_probabilities(y_prob) -> np.ndarray:
    arr = np.asarray(y_prob, dtype=float)
    if arr.ndim > 1:
        arr = arr[:, 1]
    return np.clip(arr, 0.0, 1.0)


def recall_at_specificity(y_true, y_prob, target_specificity: float = 0.8) -> float:
    """Sensitivity at a fixed specificity (the clinically readable operating point)."""
    y_true = np.asarray(y_true).astype(int)
    fpr, tpr, _ = roc_curve(y_true, _as_probabilities(y_prob))
    specificity = 1.0 - fpr
    idx = int(np.argmin(np.abs(specificity - target_specificity)))
    return float(tpr[idx])


def specificity_at_recall(y_true, y_prob, target_recall: float = 0.8) -> float:
    y_true = np.asarray(y_true).astype(int)
    fpr, tpr, _ = roc_curve(y_true, _as_probabilities(y_prob))
    eligible = tpr >= target_recall
    if not eligible.any():
        return float("nan")
    idx = int(np.argmax(np.where(eligible, 1.0 - fpr, -1.0)))
    return float(1.0 - fpr[idx])


def metrics_at_threshold(y_true, y_prob, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = _as_probabilities(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "predicted_positive_rate": float(y_pred.mean()),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "recall_at_specificity_0.8": recall_at_specificity(y_true, y_prob, 0.8),
        "specificity_at_recall_0.8": specificity_at_recall(y_true, y_prob, 0.8),
    }


def _stratified_indices(y_true: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    positives = np.flatnonzero(y_true == 1)
    negatives = np.flatnonzero(y_true == 0)
    return np.concatenate(
        [
            rng.choice(positives, size=len(positives), replace=True),
            rng.choice(negatives, size=len(negatives), replace=True),
        ],
    )


def bootstrap_ci(
    y_true,
    y_prob,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Percentile bootstrap CI with positivity preserved in every resample."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = _as_probabilities(y_prob)
    rng = np.random.default_rng(seed)

    point = float(metric_fn(y_true, y_prob))
    samples = []
    for _ in range(n_boot):
        idx = _stratified_indices(y_true, rng)
        try:
            samples.append(float(metric_fn(y_true[idx], y_prob[idx])))
        except ValueError:
            continue

    if not samples:
        return {"point": point, "low": float("nan"), "high": float("nan")}

    alpha = (1.0 - confidence) / 2.0
    return {
        "point": point,
        "low": float(np.quantile(samples, alpha)),
        "high": float(np.quantile(samples, 1 - alpha)),
        "n_boot": len(samples),
        "confidence": confidence,
    }


def full_metric_report(
    y_true,
    y_prob,
    threshold: float,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Point estimates plus bootstrap CIs for every headline metric."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = _as_probabilities(y_prob)

    report = {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "pr_auc": bootstrap_ci(
            y_true,
            y_prob,
            average_precision_score,
            n_boot,
            confidence,
            seed,
        ),
        "roc_auc": bootstrap_ci(y_true, y_prob, roc_auc_score, n_boot, confidence, seed),
        **calibration_metrics(y_true, y_prob),
        "brier_score": bootstrap_ci(
            y_true,
            y_prob,
            brier_score_loss,
            n_boot,
            confidence,
            seed,
        ),
        "operating_point": metrics_at_threshold(y_true, y_prob, threshold),
    }
    return report


def subgroup_report(
    y_true,
    y_prob,
    groups,
    threshold: float,
    min_n: int = 30,
    n_boot: int = 300,
    seed: int = 42,
) -> dict:
    """Per-subgroup performance with a reliability floor.

    A subgroup below ``min_n`` is reported with its counts and explicitly marked
    unreliable instead of being published as if it were evidence.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = _as_probabilities(y_prob)
    groups = np.asarray(groups)

    def _label(value) -> str:
        text = str(value)
        if text in {"nan", "None", "NaN", ""}:
            return "Unknown"
        return text

    out: dict[str, dict] = {}
    for value in sorted({_label(g) for g in groups}):
        mask = np.array([_label(g) == value for g in groups])
        n = int(mask.sum())
        positives = int(y_true[mask].sum()) if n else 0
        entry: dict = {
            "n": n,
            "positives": positives,
            "prevalence": round(positives / n, 6) if n else 0.0,
            "reliable": bool(n >= min_n and positives >= 10),
        }
        if n:
            # Calibration by group: if the model says 20% for a group that is
            # readmitted 10% of the time, the score is misleading for them even
            # when ranking quality looks fine.
            mean_predicted = float(np.mean(y_prob[mask]))
            observed = float(positives / n)
            entry["mean_predicted"] = round(mean_predicted, 6)
            entry["observed_rate"] = round(observed, 6)
            entry["calibration_gap"] = round(abs(mean_predicted - observed), 6)
        else:
            entry["mean_predicted"] = None
            entry["observed_rate"] = None
            entry["calibration_gap"] = None
        if n and positives and positives < n:
            entry["pr_auc"] = bootstrap_ci(
                y_true[mask],
                y_prob[mask],
                average_precision_score,
                min(n_boot, 300),
                seed=seed,
            )
            entry["operating_point"] = metrics_at_threshold(
                y_true[mask],
                y_prob[mask],
                threshold,
            )
        else:
            entry["pr_auc"] = None
            entry["operating_point"] = None
        out[value] = entry
    return out


def max_calibration_gap(subgroups: dict) -> float | None:
    """Largest |mean predicted - observed rate| across reliable subgroups."""
    gaps = [
        entry["calibration_gap"]
        for entry in subgroups.values()
        if entry.get("reliable") and entry.get("calibration_gap") is not None
    ]
    if not gaps:
        return None
    return float(max(gaps))


def equal_opportunity_gap(subgroups: dict) -> float | None:
    """Max-min recall across reliable subgroups (lower is fairer)."""
    recalls = [
        entry["operating_point"]["recall"]
        for entry in subgroups.values()
        if entry.get("reliable") and entry.get("operating_point")
    ]
    if len(recalls) < 2:
        return None
    return float(max(recalls) - min(recalls))


def cross_validate(
    df,
    model_factory: Callable[[], object],
    target_col: str = "readmitted",
    group_col: str = "patient_nbr",
    folds: int = 5,
    repeats: int = 1,
    seed: int = 42,
) -> dict:
    """Patient-grouped, stratified cross-validation with preprocessing inside folds.

    Preprocessing is fitted inside each fold, so imputation, one-hot encoding and
    scaling never see the held-out patients. No resampling is applied: the folds
    keep the real prevalence, which is what the served model will face.
    """
    y = df[target_col].to_numpy()
    oof = np.full(len(df), np.nan)
    fold_records = []

    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed + repeat,
        )
        for fold, (train_idx, test_idx) in enumerate(
            splitter.split(df, y, df[group_col]),
        ):
            train_df = df.iloc[train_idx]
            test_df = df.iloc[test_idx]

            preprocessor = ReadmissionPreprocessor()
            preprocessor.fit(train_df.drop(columns=[target_col]))
            X_train = preprocessor.transform(train_df.drop(columns=[target_col]))
            X_test = preprocessor.transform(test_df.drop(columns=[target_col]))

            model = model_factory()
            model.fit(X_train, train_df[target_col])

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)[:, 1]
            else:
                probs = model.predict(X_test)

            fold_records.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "n": int(len(test_df)),
                    "positives": int(test_df[target_col].sum()),
                    "pr_auc": float(average_precision_score(test_df[target_col], probs)),
                    "roc_auc": float(roc_auc_score(test_df[target_col], probs)),
                    "brier_score": float(brier_score_loss(test_df[target_col], probs)),
                },
            )
            if repeat == 0:
                oof[test_idx] = probs

    def _agg(key: str) -> dict:
        values = np.array([r[key] for r in fold_records], dtype=float)
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }

    return {
        "folds": folds,
        "repeats": repeats,
        "n_folds_evaluated": len(fold_records),
        "fold_metrics": fold_records,
        "pr_auc": _agg("pr_auc"),
        "roc_auc": _agg("roc_auc"),
        "brier_score": _agg("brier_score"),
        "oof_predictions": oof,
    }
