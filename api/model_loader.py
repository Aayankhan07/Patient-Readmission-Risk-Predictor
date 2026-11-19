import json
import logging
import os
import time
from typing import Callable, TypeVar

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from api.cache import BoundedTTLCache
from src.data.loader import generate_synthetic_data
from src.data.preprocessor import ReadmissionPreprocessor, preprocess_raw_dataset
from src.utils.config import PREPROCESSOR_PATH

T = TypeVar("T")
_logger = logging.getLogger("prrp.model_loader")


def with_retries(
    operation: Callable[[], T],
    attempts: int = 3,
    base_delay: float = 0.5,
    label: str = "operation",
) -> T:
    """Retries a dependency call with exponential backoff (P1 item 10).

    Registry and tracking-server reads are the fragile part of startup: a
    container that starts before MLflow finishes booting used to fall through to
    the synthetic fallback model for its whole lifetime.
    """
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:  # noqa: BLE001 - retried below
            last_error = error
            if attempt == attempts:
                break
            delay = base_delay * (2 ** (attempt - 1))
            _logger.warning(
                "%s failed (attempt %s/%s): %s; retrying in %.1fs",
                label,
                attempt,
                attempts,
                error,
                delay,
            )
            time.sleep(delay)
    assert last_error is not None
    raise last_error


class ModelState:
    """Holds the loaded champion model, preprocessor, and background dataset for the API's lifetime."""

    def __init__(self) -> None:
        self.model = None
        self.preprocessor = None
        self.X_background = None
        self.model_type = "unknown"
        self.model_run_id = "dummy"
        self.model_version = "unloaded"
        self.loaded = False
        # Bounded TTL cache: an unbounded dict grew with every scored patient.
        self.predictions_store = BoundedTTLCache()
        self.registry_version = None
        self.redis_client = None
        self.use_redis = False
        self._redis_imported = False
        # Serving metadata written by scripts/train_baselines.py: the calibrated
        # threshold and the lineage of the champion.
        self.calibrator = None
        self.threshold = 0.5
        self.serving_metadata = {}
        self.dataset_sha256 = None

    def _get_redis(self):
        """Lazily import redis so the module can be imported without redis installed."""
        import redis

        self._redis_imported = True
        return redis

    # ------------------------------------------------------------------
    # Cache helpers. Every cache access goes through these so the in-memory
    # path stays bounded and cache activity is observable.
    # ------------------------------------------------------------------

    @property
    def cache_backend(self) -> str:
        return "redis" if (self.use_redis and self.redis_client) else "memory"

    def cache_set(self, key: str, value, ttl: int = 3600) -> None:
        if self.use_redis and self.redis_client:
            try:
                if isinstance(value, pd.DataFrame):
                    self.redis_client.setex(key, ttl, value.to_json(orient="split"))
                else:
                    self.redis_client.setex(key, ttl, json.dumps(value, default=str))
                return
            except Exception:
                logging.getLogger("prrp.cache").warning(
                    "redis set failed; falling back to memory",
                )
        self.predictions_store.set(key, value)

    def cache_get(self, key: str):
        if self.use_redis and self.redis_client:
            try:
                raw = self.redis_client.get(key)
                if raw is None:
                    return None
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    return pd.read_json(raw, orient="split")
            except Exception:
                logging.getLogger("prrp.cache").warning(
                    "redis get failed; falling back to memory",
                )
        return self.predictions_store.get(key)

    def cache_delete(self, key: str) -> None:
        if self.use_redis and self.redis_client:
            try:
                self.redis_client.delete(key)
            except Exception:
                pass
        self.predictions_store.pop(key, None)

    def cache_stats(self) -> dict:
        stats = self.predictions_store.stats()
        stats["backend"] = self.cache_backend
        return stats

    def store_prediction(self, patient_id: str, preprocessed_df: pd.DataFrame) -> None:
        """Caches preprocessed features for the explanation job."""
        self.cache_set(f"pred:{patient_id}", preprocessed_df)

    def retrieve_prediction(self, patient_id: str) -> pd.DataFrame | None:
        """Retrieves cached preprocessed features."""
        value = self.cache_get(f"pred:{patient_id}")
        if isinstance(value, pd.DataFrame):
            return value
        if isinstance(value, dict):
            return pd.DataFrame(value)
        return None

    def load(self) -> None:
        """Loads preprocessor, background dataset, and champion model, training fallbacks if needed."""
        # Initialize Redis Cache Connection (lazy import so the module loads without redis)
        redis_host = os.environ.get("REDIS_HOST", "localhost")
        try:
            import redis as _redis

            self.redis_client = _redis.Redis(
                host=redis_host,
                port=6379,
                db=0,
                decode_responses=True,
                socket_timeout=2,
            )
            self.redis_client.ping()
            self.use_redis = True
        except Exception:
            self.use_redis = False

        # 1. Load Preprocessor
        if os.path.exists(PREPROCESSOR_PATH):
            self.preprocessor = joblib.load(PREPROCESSOR_PATH)
        else:
            # Create dummy data and fit preprocessor
            dummy_raw = generate_synthetic_data(
                "data/raw/diabetic_data.csv",
                num_samples=100,
            )
            dummy_clean = preprocess_raw_dataset(dummy_raw)
            X_dummy = dummy_clean.drop(columns=["readmitted"])

            preprocessor = ReadmissionPreprocessor()
            preprocessor.fit(X_dummy)

            os.makedirs(os.path.dirname(PREPROCESSOR_PATH), exist_ok=True)
            joblib.dump(preprocessor, PREPROCESSOR_PATH)
            self.preprocessor = preprocessor

        # 1b. Load the calibrator and decision threshold for the champion.
        metadata_path = os.path.join(os.path.dirname(PREPROCESSOR_PATH), "serving_metadata.json")
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, encoding="utf-8") as handle:
                    self.serving_metadata = json.load(handle)
                self.threshold = float(self.serving_metadata.get("threshold", 0.5))
                self.dataset_sha256 = self.serving_metadata.get("lineage", {}).get(
                    "dataset_sha256",
                )
            except Exception:
                self.serving_metadata = {}

        calibrator_path = os.path.join(os.path.dirname(PREPROCESSOR_PATH), "calibrator.pkl")
        if os.path.exists(calibrator_path):
            try:
                self.calibrator = joblib.load(calibrator_path)
            except Exception:
                self.calibrator = None

        # 2. Setup Background Dataset
        processed_train_path = os.path.join(
            os.path.dirname(PREPROCESSOR_PATH).replace("models", "data/processed"),
            "train_processed.csv",
        )
        if os.path.exists(processed_train_path):
            train_df = pd.read_csv(processed_train_path)
            if "readmitted" in train_df.columns:
                train_df = train_df.drop(columns=["readmitted"])
            self.X_background = train_df
        else:
            # Generate synthetic preprocessed features
            dummy_feats = self.preprocessor.feature_columns_
            dummy_data = np.random.normal(0, 1, size=(100, len(dummy_feats)))
            self.X_background = pd.DataFrame(dummy_data, columns=dummy_feats)

        # 3. Load Model from MLflow
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
        if tracking_uri.startswith("http"):
            import requests

            try:
                requests.get(tracking_uri, timeout=1.0)
                mlflow.set_tracking_uri(tracking_uri)
            except Exception:
                mlflow.set_tracking_uri("mlruns")
        else:
            mlflow.set_tracking_uri(tracking_uri)

        client = MlflowClient()

        try:
            # 1. Try loading using modern MLflow 2.x alias 'champion'
            try:
                latest_version = with_retries(
                    lambda: client.get_model_version_by_alias(
                        "readmission_champion",
                        "champion",
                    ),
                    label="mlflow champion alias lookup",
                )
                self.registry_version = str(getattr(latest_version, "version", "") or "")
                run_id = latest_version.run_id
                run_data = client.get_run(run_id)
                model_type = run_data.data.tags.get("model_type", "unknown")

                model_uri = "models:/readmission_champion@champion"
                if model_type == "ann":
                    self.model = mlflow.tensorflow.load_model(model_uri)
                else:
                    self.model = mlflow.sklearn.load_model(model_uri)

                self.model_type = model_type
                self.model_run_id = run_id
                self.model_version = f"{model_type}_run_{run_id[:8]}"
                self.loaded = True
            except Exception:
                # 2. Legacy stage fallback
                prod_versions = with_retries(
                    lambda: client.get_latest_versions(
                        "readmission_champion",
                        stages=["Production"],
                    ),
                    label="mlflow stage lookup",
                )
                if prod_versions:
                    latest_version = prod_versions[0]
                    self.registry_version = str(
                        getattr(latest_version, "version", "") or "",
                    )
                    run_id = latest_version.run_id
                    run_data = client.get_run(run_id)
                    model_type = run_data.data.tags.get("model_type", "unknown")

                    model_uri = "models:/readmission_champion/Production"
                    if model_type == "ann":
                        self.model = mlflow.tensorflow.load_model(model_uri)
                    else:
                        self.model = mlflow.sklearn.load_model(model_uri)

                    self.model_type = model_type
                    self.model_run_id = run_id
                    self.model_version = f"{model_type}_run_{run_id[:8]}"
                    self.loaded = True
        except Exception:
            pass

        # If registry loading failed, look for any completed MLflow runs in local file storage
        if self.model is None:
            try:
                experiments = client.search_experiments()
                best_run = None
                best_pr_auc = -1.0

                for exp in experiments:
                    runs = client.search_runs(
                        exp.experiment_id,
                        order_by=["metrics.pr_auc DESC"],
                    )
                    if runs:
                        top_run = runs[0]
                        pr_auc = top_run.data.metrics.get("pr_auc", 0.0)
                        if pr_auc > best_pr_auc:
                            best_pr_auc = pr_auc
                            best_run = top_run

                if best_run:
                    run_id = best_run.info.run_id
                    model_type = best_run.data.tags.get("model_type", "unknown")

                    model_uri = f"runs:/{run_id}/model"
                    if model_type == "ann":
                        self.model = mlflow.tensorflow.load_model(model_uri)
                    else:
                        self.model = mlflow.sklearn.load_model(model_uri)

                    self.model_type = model_type
                    self.model_run_id = run_id
                    self.model_version = f"{model_type}_run_{run_id[:8]}"
                    self.loaded = True
            except Exception:
                pass

        # 4. Final Fallback: Train a dummy LogisticRegression so the server is functional
        if self.model is None:
            from sklearn.linear_model import LogisticRegression

            # Train on synthetic data matching background size
            n_samples = len(self.X_background)
            dummy_target = np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2])
            if len(np.unique(dummy_target)) < 2 and n_samples >= 2:
                dummy_target[0] = 0
                dummy_target[1] = 1

            dummy_model = LogisticRegression(random_state=42)
            dummy_model.fit(self.X_background, dummy_target)

            self.model = dummy_model
            self.model_type = "logistic_regression"
            self.model_run_id = "dummy_fallback"
            self.model_version = "logistic_regression_run_dummy_fallback"
            self.loaded = True

    def predict_proba_batch(self, df_preprocessed) -> np.ndarray:
        """Scores every row of a preprocessed frame in one model call.

        Batch scoring shares the single-row path's calibration so a bulk row and
        a single request cannot disagree about the same patient.
        """
        if self.model is None:
            raise RuntimeError("model is not loaded")

        if self.model_type == "ann":
            vals = (
                df_preprocessed.values
                if isinstance(df_preprocessed, pd.DataFrame)
                else df_preprocessed
            )
            preds = np.asarray(
                self.model.predict(vals.astype(np.float32), verbose=0),
            ).reshape(-1)
            raw = preds.astype(float)
        elif hasattr(self.model, "predict_proba"):
            pred_proba = np.asarray(self.model.predict_proba(df_preprocessed))
            if pred_proba.ndim > 1 and pred_proba.shape[1] > 1:
                raw = pred_proba[:, 1].astype(float)
            else:
                raw = pred_proba.reshape(-1).astype(float)
        else:
            raw = np.asarray(self.model.predict(df_preprocessed), dtype=float).reshape(-1)

        if self.calibrator is not None:
            try:
                return np.clip(
                    np.asarray(self.calibrator.transform(raw), dtype=float),
                    0.0,
                    1.0,
                )
            except Exception:
                return raw
        return raw

    def predict_proba(self, df_preprocessed) -> float:
        """Runs inference and returns the calibrated class-1 probability.

        The calibrator is fitted on held-out validation rows, so the returned
        probability can be compared with the stored decision threshold.
        """
        return float(self.predict_proba_batch(df_preprocessed)[0])


model_state = ModelState()
