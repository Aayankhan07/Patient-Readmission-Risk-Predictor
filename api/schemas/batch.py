"""Request/response contract for ``POST /predict/batch`` (P1 item 8)."""

from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH_ROWS = 1000


class BatchRequest(BaseModel):
    """A roster of patients, capped so one request cannot exhaust the worker."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "patients": [
                    {
                        "age": "[60-70)",
                        "time_in_hospital": 4,
                        "num_procedures": 2,
                        "num_medications": 15,
                        "number_diagnoses": 7,
                        "A1Cresult": "None",
                        "insulin": "No",
                        "diabetesMed": "Yes",
                    },
                ],
            },
        },
    )

    # Rows are untyped dicts on purpose: one malformed row must produce a row
    # error, not a 422 that discards the other 999.
    patients: list[dict] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_ROWS,
        description=f"Patient objects; at most {MAX_BATCH_ROWS} per request.",
    )
    request_id: str | None = Field(
        default=None,
        description="Caller-supplied correlation id, echoed in the response.",
    )


class BatchRowResult(BaseModel):
    index: int
    patient_id: str | None = None
    risk_score: float | None = None
    risk_tier: str | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    request_id: str
    model_version: str
    threshold: float
    scored: int
    failed: int
    results: list[BatchRowResult]
