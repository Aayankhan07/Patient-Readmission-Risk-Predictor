"""Explainer wrappers, ANN builder and the Optuna tuner entry point."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.explainability.shap_explainer import explain_patient_shap, get_shap_explainer


def small_problem(n=80, features=6, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(n, features)),
        columns=[f"f{i}" for i in range(features)],
    )
    y = (X["f0"] + rng.normal(0, 0.5, n) > 0).astype(int)
    model = LogisticRegression(max_iter=200).fit(X, y)
    return model, X, y


def test_shap_explainer_is_linear_for_logistic_regression():
    model, X, _ = small_problem()
    explainer = get_shap_explainer(model, X)
    assert explainer.__class__.__name__ == "LinearExplainer"


def test_shap_explanation_covers_every_feature_and_has_a_base_value():
    model, X, _ = small_problem()
    values, base = explain_patient_shap(model, X, X.iloc[[0]])
    assert set(values) == set(X.columns)
    assert all(np.isfinite(list(values.values())))
    assert np.isfinite(base)


def test_shap_contributions_sum_towards_the_prediction():
    model, X, _ = small_problem()
    values, base = explain_patient_shap(model, X, X.iloc[[0]])
    logit = base + sum(values.values())
    probability = 1 / (1 + np.exp(-logit))
    predicted = model.predict_proba(X.iloc[[0]])[0, 1]
    assert probability == pytest.approx(predicted, abs=0.15)


def test_shap_accepts_a_large_background_by_summarising_it():
    model, X, _ = small_problem(n=200)
    explainer = get_shap_explainer(model, X)
    assert explainer is not None


def test_ann_builder_compiles_with_the_configured_architecture():
    pytest.importorskip("tensorflow")
    from src.models.ann import build_ann_model
    from src.utils.config import PARAMS

    model = build_ann_model(input_dim=10, learning_rate=0.01)
    assert model.input_shape == (None, 10)
    assert model.output_shape == (None, 1)
    assert model.optimizer.learning_rate.numpy() == pytest.approx(0.01)
    assert model.layers[-1].activation.__name__ in {"sigmoid", "linear"}
    assert len(PARAMS["ann"]["architecture"]) >= 2


def test_tuner_runs_one_trial_and_returns_the_best_params():
    pytest.importorskip("optuna")
    from src.models.tuner import tune_model

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] > 0).astype(int)

    result = tune_model("logistic_regression", X, y, n_trials=1, timeout=60)
    assert result is not None
