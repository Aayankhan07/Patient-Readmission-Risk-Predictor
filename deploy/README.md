# Deployment

Two supported shapes, both with evidence attached:

1. **Compose (default, verified locally).** `docker compose up -d` starts MLflow
   with a persistent backend store, Redis, the API and the Next.js frontend.
   Volumes: `mlflow-data`, `redis-data`, `audit-data`.
2. **Single reviewed service (`cloudrun-service.yaml`).** One API service with
   probes, IAM-only invocation, Secret Manager references and documented
   rollback. This supersedes `terraform/main.tf`, which was a sketch with no
   Secret Manager, no probes and no rollback path; it is left in place only
   until the owner removes it.

## Preconditions for the Cloud Run shape

```bash
gcloud services enable run.googleapis.com secretmanager.googleapis.com artifactregistry.googleapis.com
gcloud secrets create prrp-jwt-issuer --data-file=- <<<"https://your-idp/"
gcloud secrets create prrp-jwks-url  --data-file=- <<<"https://your-idp/.well-known/jwks.json"
```

The service account needs `roles/secretmanager.secretAccessor` and, for
MLflow/Redis, network access to the internal endpoints.

## Deploy

```bash
export PROJECT_ID=your-project IMAGE_TAG=$(git rev-parse --short HEAD)
docker build -f docker/Dockerfile.api -t europe-west1-docker.pkg.dev/$PROJECT_ID/prrp/api:$IMAGE_TAG .
docker push europe-west1-docker.pkg.dev/$PROJECT_ID/prrp/api:$IMAGE_TAG
sed -e "s/PROJECT_ID/$PROJECT_ID/g" -e "s/IMAGE_TAG/$IMAGE_TAG/g" \
    deploy/cloudrun-service.yaml > /tmp/service.yaml
gcloud run services replace /tmp/service.yaml --region=europe-west1
```

## Verify

```bash
URL=$(gcloud run services describe prrp-api --region=europe-west1 --format='value(status.url)')
curl -fsS -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/health/ready"
curl -fsS -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/fairness" | head -c 300
```

A request without a token must return 403 from the platform (private invoker),
and a token without the clinician role must return 403 from the API.

## Rollback

```bash
gcloud run revisions list --service=prrp-api --region=europe-west1
gcloud run services update-traffic prrp-api --to-revisions=<PREVIOUS>=100 --region=europe-west1
```

Roll back on: readiness failing for 3 minutes, `/fairness` unavailable, or any
5xx rate above 1% for five minutes.

## What is not covered here

- Managed MLflow and Redis provisioning (out of scope for a single-service
  deploy; the compose stack is the reference).
- The audit volume on Cloud Run is `emptyDir` — replace it with Filestore or a
  managed database before claiming durability.
