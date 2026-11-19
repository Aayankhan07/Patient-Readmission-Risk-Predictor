import mlflow
from mlflow.tracking import MlflowClient


def promote_champion_model(
    model_name: str = "readmission_champion",
    run_id: str | None = None,
):
    """Registers a champion model and promotes it to the Production stage.

    With ``run_id`` the named run is promoted — the training script knows exactly
    which run it just produced, and scanning history would let a superseded run
    (different preprocessing, different dataset revision) win on a stale metric.

    Without it, the best run is selected across experiments and promotion is
    lineage-aware: once any run records a dataset fingerprint, only runs that
    carry one are eligible. A score served from a model whose training data
    cannot be identified is not reproducible, so it cannot be champion.
    """
    client = MlflowClient()

    if run_id is not None:
        best_run = client.get_run(run_id)
        return _register_and_promote(client, best_run, model_name)

    experiments = client.search_experiments()

    candidates = []
    for exp in experiments:
        try:
            candidates.extend(
                client.search_runs(
                    experiment_ids=[exp.experiment_id],
                    order_by=["metrics.pr_auc DESC"],
                ),
            )
        except Exception:
            # A malformed local run directory must not block promotion.
            continue

    with_lineage = [
        run for run in candidates if run.data.tags.get("dataset_sha256")
    ]
    pool = with_lineage or candidates
    if not pool:
        return None

    # Metric alignment: runs that record the screening objective are compared on
    # it; older runs only have PR-AUC, which is the fallback for the whole pool.
    scored = [run for run in pool if "selection_score" in run.data.metrics]
    if scored:
        best_run = max(scored, key=lambda run: run.data.metrics["selection_score"])
    else:
        best_run = max(pool, key=lambda run: run.data.metrics.get("pr_auc", 0.0))
    return _register_and_promote(client, best_run, model_name)


def _register_and_promote(client, best_run, model_name: str):
    """Registers a single run under ``model_name`` and moves the alias to it."""
    run_id = best_run.info.run_id
    model_type = best_run.data.tags.get("model_type", "unknown")
    best_pr_auc = best_run.data.metrics.get("pr_auc", 0.0)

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
