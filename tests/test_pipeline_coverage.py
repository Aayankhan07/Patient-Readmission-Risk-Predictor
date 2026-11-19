"""Coverage for the grouped CV harness, the generic explainer path and the
preprocessing helpers the pipeline scripts call."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.data.preprocessor import (
    ReadmissionPreprocessor,
    apply_smote,
    preprocess_raw_dataset,
)
from src.evaluation.evaluation import cross_validate
from src.explainability.shap_explainer import explain_patient_shap, get_shap_explainer


def cohort_frame(n_patients=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for patient in range(n_patients):
        rows.append(
            {
                "encounter_id": 100000 + patient,
                "patient_nbr": 500000 + patient,
                "race": rng.choice(["Caucasian", "AfricanAmerican"]),
                "gender": rng.choice(["Male", "Female"]),
                "age": rng.choice(["[50-60)", "[60-70)", "[70-80)"]),
                "time_in_hospital": int(rng.integers(1, 10)),
                "num_procedures": int(rng.integers(0, 5)),
                "num_medications": int(rng.integers(1, 30)),
                "number_diagnoses": int(rng.integers(1, 9)),
                "A1Cresult": rng.choice(["None", ">7", ">8"]),
                "insulin": rng.choice(["No", "Steady", "Up"]),
                "diabetesMed": rng.choice(["No", "Yes"]),
                "diag_1": rng.choice(["428", "250.83", "V57"]),
                "diag_2": "428",
                "diag_3": "276",
                "discharge_disposition_id": 1,
                "readmitted": rng.choice(["<30", "NO", "NO"]),
            },
        )
    return pd.DataFrame(rows)


def test_preprocess_raw_dataset_returns_the_cohort():
    raw = cohort_frame()
    cleaned = preprocess_raw_dataset(raw)
    assert "readmitted" in cleaned.columns
    assert len(cleaned) <= len(raw)


def test_preprocess_raw_dataset_can_return_the_report():
    cleaned, report = preprocess_raw_dataset(cohort_frame(), with_report=True)
    assert len(cleaned) == report.final_rows


def test_apply_smote_balances_the_training_split():
    frame = cohort_frame(n_patients=80)
    target = frame.pop("readmitted").map({"<30": 1, "NO": 0})
    # SMOTE runs on the encoded matrix, which is where the pipeline applies it.
    encoded = ReadmissionPreprocessor().fit_transform(
        frame.drop(columns=["encounter_id", "patient_nbr"]),
    )
    X_res, y_res = apply_smote(encoded, target)
    counts = y_res.value_counts()
    assert counts[0] == counts[1]
    assert len(X_res) == len(y_res)


def test_preprocessor_handles_unseen_categories_at_transform_time():
    train = cohort_frame(n_patients=40).drop(columns=["readmitted"])
    preprocessor = ReadmissionPreprocessor().fit(train)

    unseen = train.iloc[[0]].copy()
    unseen["age"] = "[90-100)"
    unseen["A1Cresult"] = "Normal"

    transformed = preprocessor.transform(unseen)
    assert transformed.shape[0] == 1
    assert not transformed.isna().any().any()


def test_cross_validate_returns_per_fold_and_aggregate_metrics():
    frame = cohort_frame(n_patients=80)
    frame["readmitted"] = (frame["readmitted"] == "<30").astype(int)
    frame = frame.drop(columns=["encounter_id"])

    result = cross_validate(
        frame,
        model_factory=lambda: LogisticRegression(max_iter=200),
        folds=3,
        repeats=1,
        seed=7,
    )

    assert result["folds"] == 3
    assert result["n_folds_evaluated"] == 3
    assert len(result["fold_metrics"]) == 3
    pr_auc = result["pr_auc"]
    assert {"mean", "std", "min", "max"} <= set(pr_auc)
    assert 0 <= pr_auc["mean"] <= 1
    assert len(result["oof_predictions"]) == len(frame)


def test_generic_estimator_falls_back_to_a_kernel_explainer():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 5)), columns=[f"f{i}" for i in range(5)])
    y = (X["f0"] > 0).astype(int)

    dummy = DummyClassifier(strategy="prior").fit(X, y)
    explainer = get_shap_explainer(dummy, X)
    assert explainer.__class__.__name__ == "KernelExplainer"

    values, base = explain_patient_shap(dummy, X, X.iloc[[0]])
    assert set(values) == set(X.columns)
    assert np.isfinite(base)
    assert all(np.isfinite(list(values.values())))


def test_tree_explainer_path_for_a_random_forest():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(60, 5)), columns=[f"f{i}" for i in range(5)])
    y = (X["f0"] > 0).astype(int)

    from sklearn.ensemble import RandomForestClassifier

    forest = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    explainer = get_shap_explainer(forest, X.iloc[:10])
    assert explainer.__class__.__name__ == "TreeExplainer"

    values, base = explain_patient_shap(forest, X.iloc[:10], X.iloc[[0]])
    assert set(values) == set(X.columns)
    assert isinstance(base, float)
