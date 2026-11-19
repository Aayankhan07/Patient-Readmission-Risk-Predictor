from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from api.model_loader import model_state
from api.schemas.response import ExplainPending, ExplainResponse

router = APIRouter()


@router.get(
    "/explain/{patient_id}",
    response_model=ExplainResponse,
    responses={
        202: {
            "model": ExplainPending,
            "description": "Explanation is still being computed.",
        },
        503: {"description": "Explanation circuit is open; retry after the cooldown."},
    },
)
def explain_prediction(patient_id: str):
    """Retrieves the background-calculated explanations.

    Returns 202 while pending, 200 with the payload when complete, 503 when the
    explanation circuit is open and the score is still valid.
    """
    status = model_state.cache_get(f"status:{patient_id}")

    if not status:
        raise HTTPException(
            status_code=404,
            detail=f"Patient ID {patient_id} not found in predictions cache.",
        )

    if status == "pending":
        return JSONResponse(
            status_code=202,
            content={"status": "pending", "patient_id": patient_id},
        )

    if isinstance(status, str) and status.startswith("failed"):
        if "circuit open" in status:
            raise HTTPException(status_code=503, detail=status)
        raise HTTPException(
            status_code=500,
            detail=f"Explanation processing failed: {status}",
        )

    payload = model_state.cache_get(f"explain:{patient_id}")
    if payload:
        return payload

    raise HTTPException(
        status_code=500,
        detail="Explanation payload not found despite completed status.",
    )
