"""Typed contract for the read-only audit view (P1 item 12)."""

from pydantic import BaseModel, Field


class AuditEvent(BaseModel):
    seq: int
    event_id: str
    recorded_at: str
    actor: str
    actor_role: str
    action: str
    patient_ref: str | None = None
    payload: dict
    prev_hash: str
    entry_hash: str


class AuditResponse(BaseModel):
    events: list[AuditEvent]
    next_before_seq: int | None = None


class AuditVerifyResponse(BaseModel):
    verified: bool
    events: int
    anchors: int
    head: str | None = None
    broken: dict | None = None


class StoredPrediction(BaseModel):
    """A past score, addressed by the opaque reference returned at scoring time."""

    seq: int
    patient_ref: str
    recorded_at: str
    actor: str
    actor_role: str
    entry_hash: str
    risk_score: float
    risk_tier: str
    model_version: str
    inference_ms: float | None = None
    features: dict = Field(default_factory=dict)


class OutcomeRequest(BaseModel):
    prediction_id: str = Field(
        ...,
        min_length=8,
        description="The patient_id returned by /predict for this encounter.",
    )
    readmitted_30d: bool
    source: str = Field(default="manual", max_length=64)


class OutcomeResponse(BaseModel):
    patient_ref: str
    recorded: bool
