import logging
import os

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.model_loader import model_state
from api.observability import (
    ObservabilityMiddleware,
    metrics_response,
    record_model_metrics,
    setup_logging,
    setup_tracing,
)
from api.routes import audit, explain, fairness, health, outcomes, predict
from api.security import auth_mode

setup_logging()
logger = logging.getLogger("prrp.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_state.load()
    record_model_metrics(
        threshold=model_state.threshold,
        version=model_state.model_version,
        auth_mode=auth_mode(),
    )
    logger.info(
        "model loaded",
        extra={
            "fields": {
                "model_type": model_state.model_type,
                "run_id": model_state.model_run_id,
                "registry_version": model_state.registry_version,
                "threshold": model_state.threshold,
                "dataset_sha256": model_state.dataset_sha256,
                "auth_mode": auth_mode(),
                "cache_backend": model_state.cache_backend,
            },
        },
    )
    yield
    model_state.predictions_store.clear()
    logger.info("shutdown complete")


app = FastAPI(
    title="Patient Readmission Risk Predictor (PRRP) API",
    description=(
        "Real-time readmission risk scoring with calibrated probabilities, "
        "SHAP/LIME explanations, batch scoring, subgroup fairness evidence and a "
        "hash-chained audit trail."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

# CORS for the browser-facing frontend. In production this is an explicit list.
allowed_origins_raw = os.environ.get("ALLOWED_ORIGINS", "*")
allowed_origins = (
    [origin.strip() for origin in allowed_origins_raw.split(",") if origin.strip()]
    if allowed_origins_raw != "*"
    else ["*"]
)

app.add_middleware(ObservabilityMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(predict.router, tags=["Inference"])
app.include_router(explain.router, tags=["Explainability"])
app.include_router(fairness.router, tags=["Fairness"])
app.include_router(audit.router, tags=["Audit"])
app.include_router(outcomes.router, tags=["Monitoring"])


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    """Prometheus exposition endpoint (scraped, not called by the UI)."""
    return metrics_response()


TracingSetup = setup_tracing(app)
if TracingSetup:
    logger.info("OpenTelemetry instrumentation active")
