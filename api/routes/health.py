from fastapi import APIRouter, Response, status
from mlflow.tracking import MlflowClient

from api.model_loader import model_state
from api.schemas.response import ModelInfo, ModelsResponse
from api.security import auth_mode

router = APIRouter()


@router.get("/health/live", include_in_schema=False)
def liveness():
    """Process is up. Deliberately does not touch the model or any dependency."""
    return {"status": "alive"}


@router.get("/health/ready")
def readiness(response: Response):
    """Ready to serve traffic: model and preprocessor loaded."""
    ready = bool(model_state.loaded and model_state.preprocessor is not None)
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ready" if ready else "not_ready",
        "model_loaded": bool(model_state.loaded),
        "preprocessor_loaded": model_state.preprocessor is not None,
    }


@router.get("/health")
def health_check():
    """Checks the health of the serving API and reports model lineage."""
    model_loaded = model_state.loaded
    preprocessor_loaded = model_state.preprocessor is not None

    status_value = "ok" if (model_loaded and preprocessor_loaded) else "degraded"

    return {
        "status": status_value,
        "model_loaded": model_loaded,
        "preprocessor_loaded": preprocessor_loaded,
        "version": "1.0.0",
        # Lineage: a served score can be traced to a run and a dataset.
        "model_type": model_state.model_type,
        "model_version": model_state.model_version,
        "model_run_id": model_state.model_run_id,
        "registry_version": model_state.registry_version,
        "dataset_sha256": model_state.dataset_sha256,
        "decision_threshold": model_state.threshold,
        "calibrated": model_state.calibrator is not None,
        # Operability: what a caller needs to know before trusting a score.
        "auth_mode": auth_mode(),
        "cache": model_state.cache_stats(),
    }


@router.get("/models", response_model=ModelsResponse)
def get_models():
    """Returns details of registered and logged models from MLflow."""
    client = MlflowClient()
    models_list = []
    champion_run_id = model_state.model_run_id

    try:
        experiments = client.search_experiments()
        for exp in experiments:
            runs = client.search_runs(exp.experiment_id)
            for run in runs:
                metrics = run.data.metrics
                if "pr_auc" in metrics or "pr_auc_final" in metrics:
                    pr_auc = metrics.get("pr_auc", metrics.get("pr_auc_final", 0.0))
                    roc_auc = metrics.get("roc_auc", metrics.get("roc_auc_final", 0.0))
                    f1 = metrics.get("f1", metrics.get("f1_final", 0.0))
                    accuracy = metrics.get(
                        "accuracy",
                        metrics.get("accuracy_final", 0.0),
                    )

                    model_type = run.data.tags.get(
                        "model_type",
                        run.info.run_name or "unknown",
                    )
                    model_display_name = model_type.replace("_", " ").title()

                    run_id = run.info.run_id
                    is_champ = champion_run_id is not None and run_id == champion_run_id
                    stage = "Production" if is_champ else "Archived"

                    models_list.append(
                        ModelInfo(
                            name=model_display_name,
                            stage=stage,
                            pr_auc=float(pr_auc),
                            roc_auc=float(roc_auc),
                            f1=float(f1),
                            accuracy=float(accuracy),
                            is_champion=is_champ,
                        ),
                    )
    except Exception:
        pass

    # If no champion was found, report the served model with zeros rather than
    # inventing metrics for it.
    if not any(m.is_champion for m in models_list) and model_state.loaded:
        model_type = model_state.model_type
        disp_name = model_type.replace("_", " ").title()
        if champion_run_id == "fallback":
            disp_name += " (Fallback)"

        models_list.append(
            ModelInfo(
                name=f"{disp_name} (unverified metrics)",
                stage="Serving (metrics unavailable)",
                pr_auc=0.0,
                roc_auc=0.0,
                f1=0.0,
                accuracy=0.0,
                is_champion=True,
            ),
        )

    models_list = sorted(models_list, key=lambda x: x.pr_auc, reverse=True)
    return ModelsResponse(models=models_list)
