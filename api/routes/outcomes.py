from fastapi import APIRouter, Depends, HTTPException

from api.schemas.audit import OutcomeRequest, OutcomeResponse
from api.security import Principal, require_clinician
from api.utils.audit import record_outcome

router = APIRouter()


@router.post("/outcomes", response_model=OutcomeResponse)
def submit_outcome(
    request: OutcomeRequest,
    principal: Principal = Depends(require_clinician),
):
    """Records whether a scored encounter was readmitted within 30 days.

    This is the join that makes calibration monitoring possible: scores are
    stored at prediction time, outcomes arrive later, and the monitoring job
    compares predicted probability with observed rate.
    """
    try:
        reference = record_outcome(
            patient_id=request.prediction_id,
            readmitted_30d=request.readmitted_30d,
            source=request.source,
            actor=principal.subject,
            actor_role=principal.role,
        )
    except Exception as error:  # noqa: BLE001 - storage failure is a 503
        raise HTTPException(
            status_code=503,
            detail=f"Outcome store unavailable: {error!s}",
        ) from error

    return OutcomeResponse(patient_ref=reference, recorded=True)
