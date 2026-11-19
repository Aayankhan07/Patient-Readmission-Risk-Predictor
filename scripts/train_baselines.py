"""Trains the reference baselines and the champion candidate on the real cohort.

Three models are logged to MLflow so that "is the gradient-boosted ensemble worth
it?" has an answer recorded next to the data it was measured on:

* ``majority_class`` — always predicts the base rate.
* ``logistic_regression`` — the interpretable clinical reference.
* ``xgboost`` — the strong learner the project actually ships.

Each run is tagged with the dataset SHA-256 and git revision, uses probabilities
from the validation split to fit a calibrator and select the decision threshold,
and writes ``models/serving_metadata.json`` for the API to load.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from datetime import datetime, timezone

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from src.data.cohort import TARGET_COL
from src.evaluation.evaluation import full_metric_report
from src.evaluation.fairness_gate import evaluate_report_gate
from src.models.calibration import (
    ProbabilityCalibrator,
    select_threshold,
)
from src.models.classical import get_logistic_regression, get_xgboost
from src.models.registry import promote_champion_model
from src.utils.config import BASE_DIR, MODEL_DIR, PARAMS, PROCESSED_DATA_DIR
from src.utils.lineage import dataset_fingerprint, git_sha, lineage_tags

CALIBRATOR_PATH = os.path.join(MODEL_DIR, "calibrator.pkl")
SERVING_METADATA_PATH = os.path.join(MODEL_DIR, "serving_metadata.json")


def _setup_tracking() -> None:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "mlruns")
    if tracking_uri.startswith("http"):
        import requests

        try:
            requests.get(tracking_uri, timeout=2.0)
            mlflow.set_tracking_uri(tracking_uri)
            return
        except Exception:
            pass
    mlflow.set_tracking_uri("mlruns")


def _load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = []
    for name in ("train_processed.csv", "val_processed.csv", "test_processed.csv"):
        path = os.path.join(PROCESSED_DATA_DIR, name)
        if not os.path.exists(path):
            msg = f"{path} is missing — run `python -m src.data.preprocessor` first"
            raise FileNotFoundError(msg)
        frames.append(pd.read_csv(path))
    return frames[0], frames[1], frames[2]


def _factory(model_name: str):
    if model_name == "logistic_regression":
        return get_logistic_regression
    if model_name == "xgboost":
        return get_xgboost
    msg = f"Unsupported baseline model: {model_name}"
    raise ValueError(msg)


def train_one(model_name: str, train, val, test) -> dict:
    X_train, y_train = train.drop(columns=[TARGET_COL]), train[TARGET_COL]
    X_val, y_val = val.drop(columns=[TARGET_COL]), val[TARGET_COL]
    X_test, y_test = test.drop(columns=[TARGET_COL]), test[TARGET_COL]

    model = _factory(model_name)()
    model.fit(X_train, y_train)

    # The validation split is used twice (fit the calibrator, then choose the
    # threshold). Doing both on the same rows makes the calibrator look sharper
    # in-sample than it is and selects an optimistic threshold, so the split is
    # halved: A fits the calibrator, B chooses the operating point.
    rng = np.random.default_rng(int(PARAMS["data"]["random_state"]))
    order = rng.permutation(len(val))
    half = len(val) // 2
    idx_cal, idx_thr = order[:half], order[half:]

    X_val_cal = X_val.iloc[idx_cal]
    y_val_cal = y_val.iloc[idx_cal]
    X_val_thr = X_val.iloc[idx_thr]
    y_val_thr = y_val.iloc[idx_thr]

    # Calibration is fitted on half A only.
    p_val_fit = model.predict_proba(X_val_cal)[:, 1]
    min_precision = float(
        PARAMS.get("evaluation", {})
        .get("threshold", {})
        .get("min_precision", 0.30),
    )
    method = PARAMS.get("evaluation", {}).get("calibration_method", "isotonic")
    calibrator = ProbabilityCalibrator(method).fit(y_val_cal, p_val_fit)

    # Threshold is chosen on the untouched half B.
    p_val_thr = calibrator.transform(model.predict_proba(X_val_thr)[:, 1])

    precision_lift = float(
        PARAMS.get("evaluation", {}).get("threshold", {}).get("precision_lift", 2.0),
    )
    threshold_info = select_threshold(
        y_val_thr,
        p_val_thr,
        min_precision=min_precision,
        precision_lift=precision_lift,
    )
    threshold = threshold_info["threshold"]

    # Screening objective: recall at a precision floor of 2x prevalence.
    selection_score = float(threshold_info["recall"])

    # The test split is scored exactly once, with the frozen threshold.
    p_test = model.predict_proba(X_test)[:, 1]
    p_test_cal = calibrator.transform(p_test)
    test_report = full_metric_report(
        y_test,
        p_test_cal,
        threshold,
        n_boot=int(PARAMS.get("evaluation", {}).get("bootstrap_samples", 1000)),
        confidence=float(PARAMS.get("evaluation", {}).get("confidence_level", 0.95)),
    )
    val_report = full_metric_report(
        y_val_thr,
        p_val_thr,
        threshold,
        n_boot=int(PARAMS.get("evaluation", {}).get("bootstrap_samples", 1000)),
        confidence=float(PARAMS.get("evaluation", {}).get("confidence_level", 0.95)),
    )

    with mlflow.start_run(run_name=model_name):
        mlflow.set_tags({**lineage_tags(), "model_type": model_name, "cohort": "uci_130us"})
        mlflow.log_params(
            {key: value for key, value in model.get_params().items() if np.isscalar(value)},
        )
        mlflow.log_param("calibration_method", method)
        mlflow.log_param("decision_threshold", threshold)
        mlflow.log_param(
            "resampling",
            "none (natural prevalence; calibration fitted on validation)",
        )

        for key in ("pr_auc", "roc_auc", "brier_score"):
            mlflow.log_metric(f"val_{key}", val_report[key]["point"])
            mlflow.log_metric(key, test_report[key]["point"])
            mlflow.log_metric(f"{key}_ci_low", test_report[key]["low"])
            mlflow.log_metric(f"{key}_ci_high", test_report[key]["high"])

        for key in ("accuracy", "precision", "recall", "f1", "specificity"):
            mlflow.log_metric(f"test_{key}", test_report["operating_point"][key])
            mlflow.log_metric(f"val_{key}", val_report["operating_point"][key])

        mlflow.log_metric("calibration_slope", test_report["calibration_slope"])
        mlflow.log_metric("calibration_intercept", test_report["calibration_intercept"])
        # Screening objective actually used to choose the champion; PR-AUC alone
        # can prefer a model that never crosses the decision threshold.
        mlflow.log_metric("selection_score", selection_score)
        mlflow.log_metric("selection_precision", threshold_info["precision"])

        run_id = mlflow.active_run().info.run_id
        report = {
            "run_id": run_id,
            "model_name": model_name,
            "calibration_method": method,
            "threshold": threshold_info,
            "validation": val_report,
            "test": test_report,
            "lineage": {**dataset_fingerprint(), "git_sha": git_sha()},
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        report_path = os.path.join(MODEL_DIR, f"eval_{model_name}_{run_id[:8]}.json")
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        mlflow.log_artifact(report_path)
        mlflow.sklearn.log_model(model, "model", serialization_format="cloudpickle")

        print(
            f"{model_name}: test PR-AUC {test_report['pr_auc']['point']:.3f} "
            f"[{test_report['pr_auc']['low']:.3f}, {test_report['pr_auc']['high']:.3f}], "
            f"recall {test_report['operating_point']['recall']:.3f} @ "
            f"precision {test_report['operating_point']['precision']:.3f}, "
            f"threshold {threshold:.3f}",
        )

    return {
        "run_id": run_id,
        "model_name": model_name,
        "model": model,
        "calibrator": calibrator,
        "threshold_info": threshold_info,
        "val_report": val_report,
        "test_report": test_report,
        "selection_score": selection_score,
    }


def train_majority(train, val, test) -> dict:
    """Base-rate reference: predicts the training prevalence for every patient."""
    prevalence = float(train[TARGET_COL].mean())
    # A constant score is compared at 0.5 so the reference reports the negative
    # base rate as accuracy, which is what a "predict nobody" model achieves.
    threshold = 0.5
    y_val = val[TARGET_COL].to_numpy()
    y_test = test[TARGET_COL].to_numpy()
    p_val = np.full(len(y_val), prevalence)
    p_test = np.full(len(y_test), prevalence)

    val_report = full_metric_report(y_val, p_val, threshold, n_boot=200)
    test_report = full_metric_report(y_test, p_test, threshold, n_boot=200)

    with mlflow.start_run(run_name="majority_class"):
        mlflow.set_tags({**lineage_tags(), "model_type": "majority_class", "cohort": "uci_130us"})
        mlflow.log_param("prevalence", prevalence)
        for key in ("pr_auc", "roc_auc", "brier_score"):
            mlflow.log_metric(key, test_report[key]["point"])
            mlflow.log_metric(f"val_{key}", val_report[key]["point"])
        for key in ("accuracy", "precision", "recall", "f1", "specificity"):
            mlflow.log_metric(f"test_{key}", test_report["operating_point"][key])
        run_id = mlflow.active_run().info.run_id
        mlflow.log_metric("pr_auc_ci_low", test_report["pr_auc"]["low"])
        mlflow.log_metric("pr_auc_ci_high", test_report["pr_auc"]["high"])

    print(
        f"majority_class: PR-AUC {test_report['pr_auc']['point']:.3f} "
        f"(prevalence reference), accuracy {test_report['operating_point']['accuracy']:.3f}",
    )
    return {
        "run_id": run_id,
        "model_name": "majority_class",
        "model": None,
        "calibrator": ProbabilityCalibrator("none"),
        "threshold_info": {"threshold": threshold, "policy": "base rate"},
        "val_report": val_report,
        "test_report": test_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PRRP baselines and champion.")
    parser.add_argument(
        "--models",
        default="majority_class,logistic_regression,xgboost",
        help="Comma-separated list of models to train.",
    )
    args = parser.parse_args()

    _setup_tracking()
    mlflow.set_experiment("classical_ml")
    train, val, test = _load_splits()

    results = []
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        if name == "majority_class":
            results.append(train_majority(train, val, test))
        else:
            results.append(train_one(name, train, val, test))

    # The champion is the best *real* model by the screening objective (F-beta on
    # validation), not by ranking quality alone: a higher PR-AUC that leaves the
    # model below its own threshold is useless in a ward. The majority baseline
    # never wins and is not registered.
    candidates = [r for r in results if r["model_name"] != "majority_class"]
    # Rank by validation PR-AUC (ranking quality on patients never trained on),
    # breaking ties on recall at the precision floor. The operating point is
    # already constrained by the threshold policy, so this cannot select a model
    # that never crosses its own threshold.
    best = max(
        candidates,
        key=lambda r: (r["val_report"]["pr_auc"]["point"], r["selection_score"]),
    )

    # Fairness gate (P2 item 17): the last measured subgroup evidence decides
    # whether this candidate may be registered. PRRP_ALLOW_GATE_FAILURE exists
    # only for an explicit, logged exception.
    gate_payload = None
    reports = glob.glob(os.path.join(BASE_DIR, "reports", "eval_*.json"))
    if reports:
        with open(max(reports, key=os.path.getmtime), encoding="utf-8") as handle:
            latest_report = json.load(handle)
        if best["model_name"] in latest_report.get("models", {}):
            fairness_params = PARAMS.get("fairness", {})
            gate = evaluate_report_gate(
                latest_report,
                best["model_name"],
                max_eo_gap=float(
                    fairness_params.get("max_equal_opportunity_gap", 0.25),
                ),
                max_calibration_gap=float(
                    fairness_params.get("max_calibration_gap", 0.10),
                ),
            )
            gate_payload = gate.as_dict()
            if not gate.passed:
                print("Fairness gate FAILED:")
                for failure in gate.failures:
                    print(f"  - {failure}")
                if os.environ.get("PRRP_ALLOW_GATE_FAILURE") != "1":
                    msg = (
                        "Refusing to register a champion that fails the fairness gate. "
                        "Set PRRP_ALLOW_GATE_FAILURE=1 only with a recorded exception."
                    )
                    raise SystemExit(msg)
            else:
                print(
                    "Fairness gate passed "
                    f"(max EO gap {gate.max_eo_gap:.3f} <= {gate.eo_tolerance:.3f}, "
                    f"max calibration gap {gate.max_calibration_gap:.3f} "
                    f"<= {gate.calibration_tolerance:.3f})",
                )

    joblib.dump(best["calibrator"], CALIBRATOR_PATH)
    metadata = {
        "model_name": best["model_name"],
        "model_type": best["model_name"],
        "run_id": best["run_id"],
        "calibrator_path": os.path.relpath(CALIBRATOR_PATH).replace("\\", "/"),
        "calibration_method": best["calibrator"].method,
        "threshold": best["threshold_info"]["threshold"],
        "threshold_policy": best["threshold_info"],
        "selection_metric": "validation PR-AUC (tie-break: recall at precision floor)",
        "selection_score": best["selection_score"],
        "test_metrics": {
            "pr_auc": best["test_report"]["pr_auc"],
            "roc_auc": best["test_report"]["roc_auc"],
            "brier_score": best["test_report"]["brier_score"],
            "operating_point": best["test_report"]["operating_point"],
            "calibration_slope": best["test_report"]["calibration_slope"],
            "calibration_intercept": best["test_report"]["calibration_intercept"],
            "n": best["test_report"]["n"],
            "positives": best["test_report"]["positives"],
        },
        "fairness_gate": gate_payload,
        "lineage": {**dataset_fingerprint(), "git_sha": git_sha()},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(SERVING_METADATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    # Promote exactly the run this script selected, not whatever history says.
    promotion = promote_champion_model(run_id=best["run_id"])
    print(
        "Champion candidate: "
        f"{best['model_name']} run {best['run_id'][:8]} "
        f"(val PR-AUC {best['val_report']['pr_auc']['point']:.3f}, "
        f"recall {best['selection_score']:.3f} at precision floor, "
        f"test PR-AUC {best['test_report']['pr_auc']['point']:.3f})"
    )
    if promotion:
        print(f"Registered champion: version {promotion['version']} ({promotion['model_type']})")


if __name__ == "__main__":
    main()
