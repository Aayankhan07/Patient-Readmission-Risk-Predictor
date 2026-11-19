"""Produces the evidence report the model card is rendered from.

What is measured, and on what:

* **Cross-validation** — 5-fold, patient-grouped, stratified. Preprocessing is
  refitted inside every fold, no resampling is applied, and each model is scored
  on patients it has never seen.
* **Holdout** — the 15% test patients, touched once, with the threshold selected
  from out-of-fold predictions.
* **Uncertainty** — stratified percentile bootstrap (95%) for PR-AUC, ROC-AUC and
  Brier score; calibration slope/intercept; sensitivity at 80% specificity.
* **Subgroups** — race, gender and age band with a 30-patient reliability floor.

Output: ``reports/eval_<run_id>.json`` plus the same payload as an MLflow run.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import mlflow

from src.data.cohort import TARGET_COL, build_cohort
from src.data.loader import load_raw_data
from src.data.splitter import split_data, split_report
from src.data.preprocessor import ReadmissionPreprocessor
from src.evaluation.evaluation import (
    cross_validate,
    equal_opportunity_gap,
    full_metric_report,
    max_calibration_gap,
    subgroup_report,
)
from src.evaluation.lace import lace_report
from src.models.calibration import ProbabilityCalibrator, select_threshold
from src.models.classical import get_logistic_regression, get_xgboost
from src.utils.config import BASE_DIR, PARAMS
from src.utils.lineage import dataset_fingerprint, git_sha, lineage_tags

REPORTS_DIR = os.path.join(BASE_DIR, "reports")

MODEL_FACTORIES = {
    "logistic_regression": get_logistic_regression,
    "xgboost": get_xgboost,
}

SUBGROUP_COLUMNS = ("race", "gender", "age")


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


def _cohort() -> tuple:
    raw = load_raw_data()
    cohort, report = build_cohort(raw)
    train, val, test = split_data(cohort)
    return cohort, train, val, test, report, split_report(train, val, test)


def evaluate_model(name: str, train, test, folds: int, repeats: int, min_precision: float, n_boot: int) -> dict:
    """"CV on the training patients, then one frozen evaluation on holdout."""
    factory = MODEL_FACTORIES[name]

    cv = cross_validate(
        train,
        factory,
        target_col=TARGET_COL,
        folds=folds,
        repeats=repeats,
        seed=int(PARAMS["data"]["random_state"]),
    )
    oof = cv.pop("oof_predictions")
    y_train = train[TARGET_COL].to_numpy()

    # Calibrate on out-of-fold predictions, exactly as serving does: the
    # calibrator is fitted on held-out scores, then applied to the holdout.
    calibration_method = PARAMS["evaluation"].get("calibration_method", "sigmoid")
    calibrator = ProbabilityCalibrator(calibration_method).fit(y_train, oof)
    oof_calibrated = calibrator.transform(oof)

    precision_lift = float(
        PARAMS["evaluation"]["threshold"].get("precision_lift", 2.0),
    )
    threshold_info = select_threshold(
        y_train,
        oof_calibrated,
        min_precision=min_precision,
        precision_lift=precision_lift,
    )
    threshold = threshold_info["threshold"]

    cv["threshold"] = threshold_info
    cv["calibration"] = calibration_method
    cv["oof_bootstrap"] = full_metric_report(
        y_train,
        oof_calibrated,
        threshold,
        n_boot=n_boot,
        confidence=float(PARAMS["evaluation"]["confidence_level"]),
    )

    subgroups = {}
    for column in SUBGROUP_COLUMNS:
        if column in train.columns:
            groups = subgroup_report(
                y_train,
                oof_calibrated,
                train[column].to_numpy(),
                threshold,
                n_boot=300,
            )
            subgroups[column] = {
                "groups": groups,
                "equal_opportunity_gap": equal_opportunity_gap(groups),
                "reliable_groups": sum(1 for g in groups.values() if g["reliable"]),
            }
    cv["subgroups"] = subgroups

    # Final model on all training patients, then a single holdout evaluation.
    # Preprocessing is fitted on the training patients only.
    preprocessor = ReadmissionPreprocessor()
    preprocessor.fit(train.drop(columns=[TARGET_COL]))
    X_fit = preprocessor.transform(train.drop(columns=[TARGET_COL]))
    X_holdout = preprocessor.transform(test.drop(columns=[TARGET_COL]))

    model = factory()
    model.fit(X_fit, train[TARGET_COL])
    p_test = calibrator.transform(model.predict_proba(X_holdout)[:, 1])
    holdout = full_metric_report(
        test[TARGET_COL],
        p_test,
        threshold,
        n_boot=n_boot,
        confidence=float(PARAMS["evaluation"]["confidence_level"]),
    )
    holdout_subgroups = {}
    for column in SUBGROUP_COLUMNS:
        if column in test.columns:
            groups = subgroup_report(
                test[TARGET_COL],
                p_test,
                test[column].to_numpy(),
                threshold,
                n_boot=300,
            )
            holdout_subgroups[column] = {
                "groups": groups,
                "equal_opportunity_gap": equal_opportunity_gap(groups),
                "max_calibration_gap": max_calibration_gap(groups),
                "reliable_groups": sum(1 for g in groups.values() if g["reliable"]),
            }

    return {
        "model": name,
        "cv": cv,
        "threshold": threshold_info,
        "holdout": holdout,
        "holdout_subgroups": holdout_subgroups,
        "bedside_baseline": lace_report(test, test[TARGET_COL]),
        "test_predictions": p_test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PRRP evaluation harness.")
    parser.add_argument("--models", default="logistic_regression,xgboost")
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=None)
    args = parser.parse_args()

    _setup_tracking()
    mlflow.set_experiment("evaluation")

    folds = args.folds or int(PARAMS["evaluation"]["folds"])
    repeats = args.repeats or int(PARAMS["evaluation"]["repeats"])
    n_boot = args.bootstrap or int(PARAMS["evaluation"]["bootstrap_samples"])
    min_precision = float(PARAMS["evaluation"]["threshold"]["min_precision"])

    cohort_df, train, val, test, cohort_report, splits = _cohort()
    os.makedirs(REPORTS_DIR, exist_ok=True)

    results = {}
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"Evaluating {name}: {folds}x{repeats} patient-grouped CV ...")
        results[name] = evaluate_model(
            name,
            train,
            test,
            folds,
            repeats,
            min_precision,
            n_boot,
        )
        # Predictions are large; keep them out of the JSON report.
        results[name].pop("test_predictions")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_fingerprint(),
        "git_sha": git_sha(),
        "cohort": cohort_report.as_dict(),
        "splits": splits,
        "config": {
            "folds": folds,
            "repeats": repeats,
            "bootstrap_samples": n_boot,
            "confidence": PARAMS["evaluation"]["confidence_level"],
            "threshold_policy": PARAMS["evaluation"]["threshold"],
            "calibration_method": PARAMS["evaluation"]["calibration_method"],
            "resampling": "none — natural prevalence in every fold",
        },
        "models": results,
        "baselines": {
            "prevalence_reference_pr_auc": round(cohort_report.positive_rate, 6),
            # Bedside reference point (P2 item 16): LACE on the same holdout
            # patients. Identical across models, so it is reported once.
            "lace": next(iter(results.values()))["bedside_baseline"],
        },
    }

    with mlflow.start_run(run_name="evaluation_harness"):
        mlflow.set_tags(lineage_tags())
        mlflow.log_param("folds", folds)
        mlflow.log_param("repeats", repeats)
        mlflow.log_param("models", ",".join(results))
        run_id = mlflow.active_run().info.run_id
        payload["run_id"] = run_id

        report_path = os.path.join(REPORTS_DIR, f"eval_{run_id}.json")
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        mlflow.log_artifact(report_path)

        # Summary metrics for the MLflow comparison view.
        for name, result in results.items():
            mlflow.log_metric(f"{name}_cv_pr_auc", result["cv"]["pr_auc"]["mean"])
            mlflow.log_metric(f"{name}_holdout_pr_auc", result["holdout"]["pr_auc"]["point"])
            mlflow.log_metric(f"{name}_holdout_recall", result["holdout"]["operating_point"]["recall"])
            mlflow.log_metric(f"{name}_holdout_precision", result["holdout"]["operating_point"]["precision"])

    print(f"Wrote {report_path}")
    for name, result in results.items():
        hold = result["holdout"]
        cv = result["cv"]["pr_auc"]
        print(
            f"{name}: CV PR-AUC {cv['mean']:.3f} ± {cv['std']:.3f} | "
            f"holdout PR-AUC {hold['pr_auc']['point']:.3f} "
            f"[{hold['pr_auc']['low']:.3f}, {hold['pr_auc']['high']:.3f}] | "
            f"recall {hold['operating_point']['recall']:.3f} @ "
            f"precision {hold['operating_point']['precision']:.3f}",
        )


if __name__ == "__main__":
    main()
