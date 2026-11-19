"""Batch endpoint tests: vectorised scoring, per-row errors, payload cap."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.model_loader import model_state

VALID_ROW = {
    "age": "[60-70)",
    "time_in_hospital": 4,
    "num_procedures": 2,
    "num_medications": 15,
    "number_diagnoses": 7,
    "A1Cresult": "None",
    "insulin": "No",
    "diabetesMed": "Yes",
}


class _StubPreprocessor:
    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame[["time_in_hospital", "num_medications"]].astype(float)


class _StubModel:
    """Scores on medication count so rows are distinguishable."""

    def predict_proba(self, frame):
        p = np.clip(frame["num_medications"].to_numpy() / 100.0, 0.0, 1.0)
        return np.column_stack([1 - p, p])


@pytest.fixture
def stub_client(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.setenv("AUTH_MODE", "disabled")

    monkeypatch.setattr(model_state, "loaded", True)
    monkeypatch.setattr(model_state, "model", _StubModel())
    monkeypatch.setattr(model_state, "model_type", "logistic_regression")
    monkeypatch.setattr(model_state, "preprocessor", _StubPreprocessor())
    monkeypatch.setattr(model_state, "calibrator", None)
    monkeypatch.setattr(model_state, "threshold", 0.138)
    monkeypatch.setattr(model_state, "model_version", "stub_run_test")

    # No context manager: entering it would run the app lifespan, reload the
    # real champion and overwrite the stubs.
    yield TestClient(app)


def test_batch_scores_valid_rows_once(stub_client):
    response = stub_client.post(
        "/predict/batch",
        json={"patients": [VALID_ROW, {**VALID_ROW, "num_medications": 60}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["scored"] == 2
    assert body["failed"] == 0
    assert body["threshold"] == pytest.approx(0.138)
    assert body["results"][0]["risk_score"] == pytest.approx(0.15)
    assert body["results"][1]["risk_tier"] == "medium"


def test_batch_reports_bad_rows_without_dropping_good_ones(stub_client):
    response = stub_client.post(
        "/predict/batch",
        json={
            "patients": [
                VALID_ROW,
                {"age": "[60-70)"},
                {**VALID_ROW, "time_in_hospital": 99},
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["scored"] == 1
    assert body["failed"] == 2
    # A sparse row must not be scored from defaults: the error names the fields.
    assert "missing required fields" in body["results"][1]["error"]
    assert "time_in_hospital" in body["results"][2]["error"]


def test_batch_rejects_empty_and_oversized_payloads(stub_client):
    assert stub_client.post("/predict/batch", json={"patients": []}).status_code == 422
    too_many = stub_client.post(
        "/predict/batch",
        json={"patients": [VALID_ROW] * 1001},
    )
    assert too_many.status_code == 422
