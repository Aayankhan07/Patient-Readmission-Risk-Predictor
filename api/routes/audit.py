from fastapi import APIRouter, Depends, Query

from api.schemas.audit import AuditResponse, AuditVerifyResponse
from api.security import Principal, require_clinician
from api.utils.audit import iter_events, verify_chain

router = APIRouter()


@router.get("/audit", response_model=AuditResponse)
def list_audit_events(
    limit: int = Query(default=50, ge=1, le=200),
    before_seq: int | None = Query(default=None, ge=1),
    principal: Principal = Depends(require_clinician),
):
    """Returns the newest audit events, newest first.

    Read-only: there is no endpoint that mutates or deletes audit rows.
    """
    events = iter_events(limit=limit, before_seq=before_seq)
    next_before = events[-1]["seq"] if len(events) == limit else None
    return AuditResponse(events=events, next_before_seq=next_before)


@router.get("/audit/verify", response_model=AuditVerifyResponse)
def verify_audit_chain(principal: Principal = Depends(require_clinician)):
    """Recomputes the hash chain and reports the first broken link."""
    state = verify_chain()
    return AuditVerifyResponse(**state)
