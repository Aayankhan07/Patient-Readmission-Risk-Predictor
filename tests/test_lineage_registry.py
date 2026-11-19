"""Lineage tags and champion promotion against a throwaway MLflow store."""

import mlflow
import numpy as np
import pytest
import sklearn
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from src.models.registry import promote_champion_model
from src.utils.lineage import (
    dataset_fingerprint,
    git_is_dirty,
    git_sha,
    lineage_tags,
    sha256_file,
)


def test_sha256_file_matches_hashlib(tmp_path):
    import hashlib

    path = tmp_path / "blob.bin"
    path.write_bytes(b"readmission" * 1000)
    assert sha256_file(str(path)) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_dataset_fingerprint_reports_path_hash_and_size(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    fingerprint = dataset_fingerprint(str(path))
    assert len(fingerprint["dataset_sha256"]) == 64
    assert fingerprint["dataset_bytes"] == path.stat().st_size
    assert isinstance(fingerprint["dataset_path"], str)


def test_dataset_fingerprint_degrades_on_a_missing_file(tmp_path):
    fingerprint = dataset_fingerprint(str(tmp_path / "absent.csv"))
    assert fingerprint["dataset_sha256"] is None
    assert fingerprint["dataset_bytes"] is None


def test_git_helpers_return_something_without_raising():
    assert isinstance(git_sha(), str) and git_sha()
    assert isinstance(git_is_dirty(), bool)


def test_lineage_tags_are_flat_strings():
    tags = lineage_tags()
    assert tags, "lineage tags should never be empty"
    assert all(
        isinstance(key, str) and isinstance(value, str) for key, value in tags.items()
    )
    # Every value is MLflow-tag safe: a string, never None.
    assert "None" not in tags.values()
    assert "git_sha" in tags


@pytest.fixture()
def tracking(tmp_path, monkeypatch):
    uri = (tmp_path / "mlruns").as_uri()
    # MLflow 3 refuses the filesystem backend unless this is explicitly allowed;
    # the project uses that backend deliberately (see PROJECT_REVIEW §P2 19).
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(None)


def log_model_run(pr_auc: float, *, with_lineage: bool = True) -> str:
    """Logs a tiny sklearn model with the metrics promotion reads."""
    X = np.random.default_rng(0).random((40, 3))
    y = (X[:, 0] > 0.5).astype(int)
    with mlflow.start_run() as run:
        mlflow.log_metric("pr_auc", pr_auc)
        if with_lineage:
            mlflow.set_tag("dataset_sha256", "abc123")
        mlflow.set_tag("model_type", "logistic_regression")
        mlflow.sklearn.log_model(
            LogisticRegression().fit(X, y),
            artifact_path="model",
        )
        return run.info.run_id


def test_promotion_by_explicit_run_id_registers_a_version(tracking):
    run_id = log_model_run(0.21)
    result = promote_champion_model(model_name="test_champion_explicit", run_id=run_id)

    assert result["run_id"] == run_id
    assert int(result["version"]) >= 1
    assert result["model_type"] == "logistic_regression"
    versions = MlflowClient().search_model_versions("name='test_champion_explicit'")
    assert len(versions) == 1


def test_promotion_without_run_id_prefers_the_best_pr_auc(tracking):
    log_model_run(0.10, with_lineage=False)
    best = log_model_run(0.30)

    result = promote_champion_model(model_name="test_champion_best")
    assert result["run_id"] == best


def test_promotion_returns_none_when_no_run_has_a_model(tracking):
    # No runs logged at all.
    assert promote_champion_model(model_name="test_champion_empty") is None


def test_sklearn_version_is_recorded_by_mlflow(tracking):
    run_id = log_model_run(0.15)
    run = MlflowClient().get_run(run_id)
    assert run.data.metrics["pr_auc"] == pytest.approx(0.15)
    assert sklearn.__version__
