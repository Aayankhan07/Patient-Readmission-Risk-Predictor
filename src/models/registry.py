import mlflow
from mlflow.tracking import MlflowClient


def promote_champion_model(model_name: str = "readmission_champion"):
    """Finds the run with the highest PR-AUC across all experiments,
    registers it, and promotes it to the Production stage.
    """
    client = MlflowClient()
    experiments = client.search_experiments()

    best_run = None
    best_pr_auc = -1.0

    for exp in experiments:
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["metrics.pr_auc DESC"],
        )
        if runs:
            top_run = runs[0]
            val = top_run.data.metrics.get("pr_auc", 0.0)
            if val > best_pr_auc:
                best_pr_auc = val
                best_run = top_run

    if best_run is None:
        return None

    run_id = best_run.info.run_id
    model_type = best_run.data.tags.get("model_type", "unknown")

    # Register the model
    model_uri = f"runs:/{run_id}/model"
    model_details = mlflow.register_model(model_uri=model_uri, name=model_name)

    # Transition to Production and Set Alias
    version = model_details.version

    try:
        # Modern MLflow 2.x alias assignment
        client.set_registered_model_alias(
            name=model_name,
            alias="champion",
            version=str(version),
        )
    except Exception:
        pass

    try:
        # Legacy stage transition (kept for backwards compatibility)
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Production",
            archive_existing_versions=True,
        )
    except Exception:
        pass

    return {
        "run_id": run_id,
        "version": version,
        "pr_auc": best_pr_auc,
        "model_type": model_type,
    }
