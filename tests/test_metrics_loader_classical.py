"""Metric helpers, data loader and model builders."""

import numpy as np
import pandas as pd
import pytest

from src.data import loader
from src.evaluation.metrics import (
    compute_metrics,
    save_confusion_matrix_plot,
    save_pr_curve_plot,
    save_roc_curve_plot,
)
from src.models.classical import (
    get_logistic_regression,
    get_random_forest,
    get_stacking_classifier,
    get_svm,
    get_xgboost,
)


def labels_and_scores(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    p = np.clip(0.1 + 0.5 * y + rng.normal(0, 0.2, n), 0.001, 0.999)
    return y, p


def test_compute_metrics_accepts_one_dimensional_probabilities():
    y, p = labels_and_scores()
    metrics = compute_metrics(y, p, threshold=0.4)
    assert 0 <= metrics["pr_auc"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    assert set(metrics) == {"accuracy", "f1", "precision", "recall", "roc_auc", "pr_auc"}


def test_compute_metrics_accepts_two_column_probabilities():
    y, p = labels_and_scores()
    two_column = np.column_stack([1 - p, p])
    assert compute_metrics(y, two_column)["pr_auc"] == pytest.approx(
        compute_metrics(y, p)["pr_auc"]
    )


def test_threshold_zero_flags_everyrow_and_one_flags_none():
    y, p = labels_and_scores()
    assert compute_metrics(y, p, threshold=0.0)["recall"] == 1.0
    assert compute_metrics(y, p, threshold=1.01)["recall"] == 0.0


@pytest.mark.parametrize(
    "saver",
    [save_confusion_matrix_plot, save_roc_curve_plot, save_pr_curve_plot],
)
def test_plot_helpers_write_a_file(tmp_path, saver):
    y, p = labels_and_scores(120)
    target = tmp_path / "nested" / "plot.png"
    saver(y, p, str(target))
    assert target.exists() and target.stat().st_size > 0


def test_plot_helpers_accept_two_column_probabilities(tmp_path):
    y, p = labels_and_scores(120)
    target = tmp_path / "roc.png"
    save_roc_curve_plot(y, np.column_stack([1 - p, p]), str(target))
    assert target.exists()


def test_synthetic_generator_writes_the_expected_schema(tmp_path):
    path = tmp_path / "raw.csv"
    frame = loader.generate_synthetic_data(str(path), num_samples=50)
    assert path.exists()
    assert len(frame) == 50
    for column in ("encounter_id", "patient_nbr", "readmitted", "diabetesMed"):
        assert column in frame.columns


def test_load_raw_data_generates_a_file_when_missing(tmp_path, monkeypatch):
    target = tmp_path / "missing" / "raw.csv"
    monkeypatch.setattr(loader, "RAW_DATA_PATH", str(target))
    frame = loader.load_raw_data()
    assert target.exists()
    assert not frame.empty


def test_load_raw_data_keeps_the_string_none(tmp_path, monkeypatch):
    path = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "encounter_id": [1, 2],
            "A1Cresult": ["None", ">8"],
            "max_glu_serum": ["None", "None"],
            "readmitted": ["NO", "<30"],
        },
    ).to_csv(path, index=False)
    monkeypatch.setattr(loader, "RAW_DATA_PATH", str(path))
    frame = loader.load_raw_data()
    # "None" is a real category, not missing data.
    assert frame["A1Cresult"].isna().sum() == 0
    assert frame.loc[1, "A1Cresult"] == ">8"
    assert frame.loc[0, "readmitted"] == "NO"


def test_model_builders_return_their_families():
    assert get_logistic_regression().max_iter >= 100
    assert get_logistic_regression({"C": 0.25}).C == 0.25
    assert get_svm().probability is True
    assert get_random_forest().n_jobs is not None
    assert get_xgboost(scale_pos_weight=3.5).scale_pos_weight == pytest.approx(3.5)


def test_logistic_regression_fits_and_predicts_probabilities():
    y, p = labels_and_scores(200)
    X = np.column_stack([p, np.random.default_rng(1).random(200)])
    model = get_logistic_regression({"max_iter": 200}).fit(X, y)
    probabilities = model.predict_proba(X)[:, 1]
    assert probabilities.min() >= 0 and probabilities.max() <= 1


def test_stacking_classifier_uses_three_base_estimators():
    model = get_stacking_classifier()
    names = [name for name, _ in model.estimators]
    assert names == ["logistic_regression", "random_forest", "xgboost"]
