# Operations runbook

Everything here is executable from a checkout; there is no hidden console.

## Daily / on-demand

```bash
python -m scripts.monitor_drift            # writes reports/drift_latest.json
python -m scripts.check_fairness_gate      # writes reports/fairness_gate.json, exit 1 on failure
curl -s localhost:8000/health | jq '{status, model_run_id, registry_version}'
curl -s localhost:8000/audit/verify | jq
```

Scrape `/metrics` for `prrp_http_request_duration_seconds`,
`prrp_predictions_total`, `prrp_cache_events_total`,
`prrp_explanation_circuit_open` and `prrp_model_threshold`. Set
`OTEL_EXPORTER_OTLP_ENDPOINT` to also emit traces; every log line carries
`request_id` and `trace_id`.

## Alert thresholds

| Signal | Warn | Alert | Action |
| :--- | :--- | :--- | :--- |
| PSI per clinical feature | 0.10 | 0.25 | Investigate the input shift; retrain if sustained |
| Outcome calibration gap | 0.05 | 0.05 (same) | Retrain and re-evaluate |
| Equal-opportunity gap (race) | 0.15 | 0.25 | Do not promote a new champion |
| Explanation circuit open | — | any | Scoring still works; investigate SHAP/LIME |

Thresholds live in `params.yaml` (`monitoring`, `fairness`).

## Retraining trigger

Start a retrain when **any** of these holds:

1. `reports/drift_latest.json` has `retrain_recommended: true` (PSI alert on a
   clinical feature, or outcome calibration beyond tolerance with ≥30 recorded
   outcomes).
2. A fairness gate run fails on the currently served model.
3. A new data extract lands (new year, new hospital, changed coding).

Procedure:

```bash
python -m src.data.preprocessor
python -m scripts.train_baselines      # refuses to register if the gate fails
python -m scripts.run_evaluation
python -m scripts.check_fairness_gate
python -m scripts.render_model_card
dvc repro                               # confirms the stages reproduce
```

Only then promote; the API picks the new alias on restart (`/health` shows the
run id and registry version).

## Rollback

The registry keeps every version. To serve the previous one:

```bash
python -m scripts.promote_champion --run-id <previous_run_id>
docker compose restart api
curl -s localhost:8000/health | jq .model_run_id   # confirm
```

If the API is broken but the model is fine, redeploy the previous image tag
(`docker compose up -d --no-deps api` with the pinned image) and keep the audit
volume mounted.

## Audit retention

```bash
python -m scripts.audit_retention --days 180 --dry-run
python -m scripts.audit_retention --days 180
```

The archive is written to `data/audit_archive/audit-<timestamp>.jsonl`; an anchor
row records its SHA-256 and the pruned head hash so `/audit/verify` still passes.
Keep archives for the period your policy requires — deleting the archive breaks
the ability to reconstruct pruned history.

## Incident: model unavailable

1. `/health/live` returning 200 but `/health/ready` 503 means the process is up
   and the model failed to load. Check logs for `mlflow` retries, then the
   registry volume (`mlflow-data`).
2. The API never silently serves a synthetic fallback: if the registry is
   unreachable it falls back only after retries and reports
   `rules: fallback` in the model version. Treat that as an incident.
