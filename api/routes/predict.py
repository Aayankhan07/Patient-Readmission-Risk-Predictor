import time
import uuid

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import ValidationError

from api.cache import CircuitBreaker
from api.model_loader import model_state
from api.observability import (
    BATCH_ROWS,
    EXPLANATION_CIRCUIT_OPEN,
    PREDICTIONS,
)
from api.schemas.batch import BatchRequest, BatchResponse, BatchRowResult
from api.schemas.patient import PatientInput
from api.schemas.response import PredictionResponse
from api.security import Principal, require_clinician
from api.utils.audit import append_events, log_prediction_audit
from src.explainability.lime_explainer import explain_patient_lime
from src.explainability.shap_explainer import explain_patient_shap

router = APIRouter()

#: Explanation work is expensive and can fail independently of scoring, so it
#: gets its own breaker: after repeated failures, jobs fail fast for a cooldown
#: instead of queueing against a broken dependency.
explanation_breaker = CircuitBreaker(failure_threshold=3, reset_timeout=30.0)

#: Spec fields that carry clinical signal, stored with each prediction so drift
#: can be measured later without any identifier.
DRIFT_FEATURES = (
    "age",
    "time_in_hospital",
    "num_procedures",
    "num_medications",
    "number_diagnoses",
    "A1Cresult",
    "insulin",
    "diabetesMed",
)


def get_risk_tier(score: float) -> str:
    if score < 0.35:
        return "low"
    if score <= 0.65:
        return "medium"
    return "high"


def _drift_snapshot(patient: PatientInput) -> dict:
    data = patient.model_dump(by_alias=True)
    return {key: data[key] for key in DRIFT_FEATURES if key in data}


def _first_validation_error(error: ValidationError) -> str:
    first = error.errors()[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    return f"{location}: {first.get('msg', 'invalid value')}"


def _missing_clinical_fields(raw: dict) -> list[str]:
    """Batch rows must carry the clinical fields explicitly.

    ``PatientInput`` gives every field a default so a single-patient form can
    start from a sample profile. In a roster that defaulting silently invents
    clinical values for a half-filled row, so a batch row is required to state
    the fields it expects to be scored on.
    """
    return [
        field
        for field in DRIFT_FEATURES
        if field not in raw or raw[field] in (None, "")
    ]


def compute_explanation_background(patient_id: str) -> None:
    """Calculates SHAP and LIME in the background, guarded by a breaker."""
    if explanation_breaker.state() == "open":
        EXPLANATION_CIRCUIT_OPEN.set(1)
        model_state.cache_set(
            f"status:{patient_id}",
            f"failed: explanation circuit open, retry in {explanation_breaker.retry_after()}s",
        )
        return

    try:
        preprocessed_df = model_state.retrieve_prediction(patient_id)
        if preprocessed_df is None:
            msg = f"No preprocessed features cached for {patient_id}"
            raise ValueError(msg)

        X_background = model_state.X_background
        if X_background is None:
            msg = "Background dataset not loaded"
            raise ValueError(msg)

        shap_dict, base_val = explain_patient_shap(
            model_state.model,
            X_background,
            preprocessed_df,
        )

        sorted_feats = sorted(
            shap_dict.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
        top_risk_factors = [feat for feat, _value in sorted_feats[:3]]

        lime_html = explain_patient_lime(
            model_state.model,
            X_background,
            preprocessed_df,
        )

        model_state.cache_set(
            f"explain:{patient_id}",
            {
                "patient_id": patient_id,
                "shap_values": shap_dict,
                "top_risk_factors": top_risk_factors,
                "base_value": base_val,
                "lime_html": lime_html,
            },
        )
        model_state.cache_set(f"status:{patient_id}", "completed")
        explanation_breaker.record_success()
        EXPLANATION_CIRCUIT_OPEN.set(0)
    except Exception as err:  # noqa: BLE001 - reported to the caller as status
        explanation_breaker.record_failure()
        EXPLANATION_CIRCUIT_OPEN.set(1 if explanation_breaker.state() == "open" else 0)
        model_state.cache_set(f"status:{patient_id}", f"failed: {err!s}")


@router.post("/predict", response_model=PredictionResponse)
def predict_readmission(
    patient: PatientInput,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(require_clinician),
):
    """Scores one patient and queues the per-patient explanation."""
    if not model_state.loaded or model_state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on server.")

    start_time = time.time()

    df = pd.DataFrame([patient.model_dump(by_alias=True)])

    try:
        df_preprocessed = model_state.preprocessor.transform(df)
        score = model_state.predict_proba(df_preprocessed)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Inference preprocessing failed: {e!s}",
        ) from e

    inference_ms = (time.time() - start_time) * 1000.0
    patient_id = str(uuid.uuid4())
    tier = get_risk_tier(score)

    model_state.store_prediction(patient_id, df_preprocessed)
    model_state.cache_set(f"status:{patient_id}", "pending")
    background_tasks.add_task(compute_explanation_background, patient_id)

    log_prediction_audit(
        patient_id=patient_id,
        risk_score=score,
        risk_tier=tier,
        model_version=model_state.model_version,
        inference_ms=inference_ms,
        actor=principal.subject,
        actor_role=principal.role,
        features=_drift_snapshot(patient),
    )
    PREDICTIONS.labels(tier=tier, mode="single").inc()

    return PredictionResponse(
        patient_id=patient_id,
        risk_score=score,
        risk_tier=tier,
        model_version=model_state.model_version,
        inference_ms=round(inference_ms, 2),
        threshold=model_state.threshold,
        calibrated=model_state.calibrator is not None,
    )


@router.post("/predict/batch", response_model=BatchResponse)
def predict_batch(
    payload: BatchRequest,
    principal: Principal = Depends(require_clinician),
):
    """Scores a roster in one vectorised pass with per-row error reporting."""
    if not model_state.loaded or model_state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on server.")

    request_id = payload.request_id or f"batch-{uuid.uuid4()}"
    results: list[BatchRowResult] = []
    valid: list[tuple[int, PatientInput]] = []

    for index, raw in enumerate(payload.patients):
        missing = _missing_clinical_fields(raw) if isinstance(raw, dict) else []
        if missing:
            results.append(
                BatchRowResult(
                    index=index,
                    error=f"missing required fields: {', '.join(missing)}",
                ),
            )
            continue
        try:
            valid.append((index, PatientInput.model_validate(raw)))
        except ValidationError as error:
            results.append(
                BatchRowResult(index=index, error=_first_validation_error(error)),
            )

    scores: list[float] = []
    scored_rows: list[tuple[int, PatientInput, str, float]] = []

    if valid:
        frame = pd.DataFrame(
            [patient.model_dump(by_alias=True) for _index, patient in valid],
        )
        try:
            preprocessed = model_state.preprocessor.transform(frame)
            scores = [float(value) for value in model_state.predict_proba_batch(preprocessed)]
        except Exception as error:  # noqa: BLE001 - surfaced per row
            for index, _patient in valid:
                results.append(
                    BatchRowResult(
                        index=index,
                        error=f"preprocessing failed: {error!s}",
                    ),
                )
            scores = []
        else:
            for (index, patient), score in zip(valid, scores, strict=True):
                patient_id = str(uuid.uuid4())
                scored_rows.append((index, patient, patient_id, score))
                results.append(
                    BatchRowResult(
                        index=index,
                        patient_id=patient_id,
                        risk_score=score,
                        risk_tier=get_risk_tier(score),
                    ),
                )

    if scored_rows:
        append_events(
            [
                {
                    "action": "predict_batch",
                    "actor": principal.subject,
                    "actor_role": principal.role,
                    "patient_id": patient_id,
                    "payload": {
                        "request_id": request_id,
                        "risk_score": round(score, 6),
                        "risk_tier": get_risk_tier(score),
                        "model_version": model_state.model_version,
                        "features": _drift_snapshot(patient),
                    },
                }
                for _index, patient, patient_id, score in scored_rows
            ],
        )

    for result in results:
        if result.error is None and result.risk_tier:
            PREDICTIONS.labels(tier=result.risk_tier, mode="batch").inc()
            BATCH_ROWS.labels(outcome="scored").inc()
        else:
            BATCH_ROWS.labels(outcome="failed").inc()

    results.sort(key=lambda row: row.index)
    scored = sum(1 for row in results if row.error is None)

    return BatchResponse(
        request_id=request_id,
        model_version=model_state.model_version,
        threshold=model_state.threshold,
        scored=scored,
        failed=len(results) - scored,
        results=results,
    )
