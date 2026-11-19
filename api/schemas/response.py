from pydantic import BaseModel


class PredictionResponse(BaseModel):
    patient_id: str
    risk_score: float
    risk_tier: str
    model_version: str
    inference_ms: float
    threshold: float | None = None
    calibrated: bool = False


class ExplainResponse(BaseModel):
    patient_id: str
    shap_values: dict[str, float]
    top_risk_factors: list[str]
    base_value: float
    lime_html: str


class ExplainPending(BaseModel):
    """Body returned with HTTP 202 while the explanation job is still running."""

    status: str
    patient_id: str


class ModelInfo(BaseModel):
    name: str
    stage: str
    pr_auc: float
    roc_auc: float
    f1: float
    accuracy: float
    is_champion: bool


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
