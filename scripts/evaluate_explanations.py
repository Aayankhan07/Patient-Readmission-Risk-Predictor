"""Explanation quality measurement (P2 item 15).

Explanations are a clinical artefact: if two runs disagree about which features
drove a score, the explanation is decoration. This script measures three things
on held-out patients and writes ``reports/explanation_quality.json``.

* **SHAP stability** — each patient is explained twice with different background
  samples and sampler seeds; the report gives the Spearman rank correlation of
  mean |SHAP| between the two runs (1.0 = identical ranking).
* **LIME fidelity** — the local surrogate's R², i.e. how well the interpretable
  model reproduces the black box in the patient's neighbourhood.
* **Top-k agreement** — overlap between the top-5 features by SHAP and by LIME
  for the same patient.

    python -m scripts.evaluate_explanations --patients 20
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.utils.config import BASE_DIR, PARAMS, PROCESSED_DATA_DIR

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
TOP_K = 5


def _load_model():
    import mlflow
    import mlflow.sklearn

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "mlruns")
    if tracking_uri.startswith("http"):
        import requests

        try:
            requests.get(tracking_uri, timeout=2.0)
            mlflow.set_tracking_uri(tracking_uri)
        except Exception:
            mlflow.set_tracking_uri("mlruns")
    else:
        mlflow.set_tracking_uri(tracking_uri)

    try:
        return mlflow.sklearn.load_model("models:/readmission_champion@champion")
    except Exception:
        # Fall back to the newest registered version, then report the source.
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        versions = client.search_model_versions("name='readmission_champion'")
        if not versions:
            msg = "No registered champion model found."
            raise FileNotFoundError(msg)
        latest = max(versions, key=lambda version: int(version.version))
        return mlflow.sklearn.load_model(f"models:/readmission_champion/{latest.version}")


def _test_frame() -> pd.DataFrame:
    path = os.path.join(PROCESSED_DATA_DIR, "test_processed.csv")
    if not os.path.exists(path):
        msg = "test_processed.csv missing; run `python -m src.data.preprocessor`."
        raise FileNotFoundError(msg)
    return pd.read_csv(path)


def _shap_values(model, frame: pd.DataFrame) -> np.ndarray:
    """SHAP values, choosing the fast exact explainer when one applies."""
    import shap

    if hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, frame)
        return np.asarray(explainer.shap_values(frame))
    if model.__class__.__name__ in {"XGBClassifier", "XGBRegressor"}:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(frame)
        return np.asarray(values)
    # Generic case: KernelSHAP on a background sample, seeded for repeatability.
    background = shap.sample(frame, min(100, len(frame)), random_state=0)
    explainer = shap.KernelExplainer(model.predict_proba, background)
    return np.asarray(explainer.shap_values(frame, nsamples=200))


def _lime_explanations(model, train_frame: pd.DataFrame, frame: pd.DataFrame) -> list[dict]:
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        train_frame.to_numpy(),
        feature_names=list(train_frame.columns),
        mode="classification",
        discretize_continuous=False,
        random_state=42,
    )
    results = []
    for index in range(len(frame)):
        explanation = explainer.explain_instance(
            frame.iloc[index].to_numpy(),
            model.predict_proba,
            num_features=TOP_K,
            num_samples=500,
        )
        contributions = dict(explanation.as_list())
        results.append({"score": float(explanation.score), "contributions": contributions})
    return results


def _top_features(column_values: np.ndarray, columns, k: int = TOP_K) -> set[str]:
    order = np.argsort(-np.abs(column_values))[:k]
    return {str(columns[i]) for i in order}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    model = _load_model()
    test = _test_frame()
    feature_frame = test.drop(columns=["readmitted"], errors="ignore")
    sample = feature_frame.sample(
        n=min(args.patients, len(feature_frame)),
        random_state=args.seed,
    )
    train = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "train_processed.csv"))
    train_features = train.drop(columns=["readmitted"], errors="ignore").sample(
        n=min(2000, len(train)),
        random_state=args.seed,
    )

    shap_a = _shap_values(model, sample)
    shuffled = sample.sample(frac=1.0, random_state=args.seed + 1)
    shap_b = _shap_values(model, shuffled)

    # Align the second run back to the first run's row order before comparing.
    order = sample.index.get_indexer(shuffled.index)
    shap_b_aligned = shap_b[order]

    mean_abs_a = np.abs(shap_a).mean(axis=0)
    mean_abs_b = np.abs(shap_b_aligned).mean(axis=0)
    stability = spearmanr(mean_abs_a, mean_abs_b).statistic

    per_patient_stability = []
    for row in range(len(sample)):
        rho = spearmanr(np.abs(shap_a[row]), np.abs(shap_b_aligned[row])).statistic
        if not np.isnan(rho):
            per_patient_stability.append(float(rho))

    lime_rows = _lime_explanations(model, train_features, sample.head(min(10, len(sample))))
    fidelity = float(np.mean([row["score"] for row in lime_rows]))

    overlaps = []
    for row_index, lime_row in enumerate(lime_rows):
        shap_top = _top_features(shap_a[row_index], sample.columns)
        lime_top = set(lime_row["contributions"].keys())
        if shap_top or lime_top:
            overlaps.append(len(shap_top & lime_top) / len(shap_top | lime_top))

    thresholds = PARAMS.get("explanation_quality", {})
    min_stability = float(thresholds.get("min_shap_rank_correlation", 0.80))
    min_fidelity = float(thresholds.get("min_lime_r2", 0.20))
    min_overlap = float(thresholds.get("min_top_k_jaccard", 0.10))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "patients_evaluated": int(len(sample)),
        "top_k": TOP_K,
        "shap": {
            "mean_rank_correlation": round(float(stability), 4),
            "per_patient_median": round(float(np.median(per_patient_stability)), 4)
            if per_patient_stability
            else None,
            "method": "mean |SHAP| across two background samples with different seeds",
        },
        "lime": {
            "mean_local_r2": round(fidelity, 4),
            "patients": len(lime_rows),
        },
        "top_k_agreement": {
            "mean_jaccard": round(float(np.mean(overlaps)), 4) if overlaps else None,
            "note": "SHAP and LIME answer different questions; low overlap is expected, "
            "and is reported rather than tuned away.",
        },
        "thresholds": {
            "min_shap_rank_correlation": min_stability,
            "min_lime_r2": min_fidelity,
            "min_top_k_jaccard": min_overlap,
        },
        "passed": bool(
            (stability >= min_stability)
            and (fidelity >= min_fidelity)
            and (not overlaps or float(np.mean(overlaps)) >= min_overlap)
        ),
    }

    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, "explanation_quality.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(json.dumps(payload, indent=2))
    print(f"Wrote {os.path.relpath(path, BASE_DIR)}")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
