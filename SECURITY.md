# Security policy

## Reporting a vulnerability

Open a private security advisory on the repository (GitHub → Security →
Advisories) rather than a public issue. Include the endpoint, the request and
what you observed. Please do not attach real patient data.

## What this project stores

| Data | Where | Protection |
| :--- | :--- | :--- |
| Scored features + score | `audit_events` (SQLite, volume `audit-data`) | Hashed per-request reference; no names/MRNs; hash-chained |
| Outcome labels | `outcome_events` | Same hashed reference |
| Session tokens | Never stored server-side | JWT verified per request; no secret in the repo |
| Dataset | `data/raw/diabetic_data.csv` (DVC) | Public, de-identified |
| Trained artefacts | MLflow registry (volume `mlflow-data`) | Local file store in this repo's deployment |

## Authentication

`AUTH_MODE=disabled` is a **development** mode. It is reported by `/health` and
logs a warning on first use. Before exposing the service:

```bash
export AUTH_MODE=jwt
export JWKS_URL=https://your-idp/.well-known/jwks.json   # or JWT_ISSUER
export JWT_AUDIENCE=prrp
export JWT_REQUIRED_ROLE=clinician
export ALLOWED_ORIGINS=https://your-frontend
```

Algorithms are pinned (RS256/ES256 for JWKS, HS256 for a shared secret with at
least 32 bytes). `exp` and `sub` are required; issuer and audience are checked
when configured.

## Known limitations

- No rate limiting; put the service behind a gateway that has it.
- The audit store is SQLite on a volume. It is append-only by code and has no
  update/delete API, but a host-level attacker can still edit the file — the
  hash chain makes that *detectable*, not impossible.
- Single-tenant deployment; there is no row-level multi-tenancy.
- No PHI should ever be sent to this API. Use the prediction UUID, not an MRN.

## Dependencies

`requirements.lock` pins the exact environment. CI builds the images, runs
Trivy on them and fails on HIGH/CRITICAL findings.
