# ADR 0005 — JWT auth and a hash-chained audit store

**Status:** accepted

## Context

Scoring was anonymous and the audit table was mutable: any process could edit a
row, and nothing recorded *who* scored an encounter. For a clinical decision
support tool that is a governance gap, not a nice-to-have.

## Decision

- **Auth:** bearer JWT verified against a JWKS document or a shared secret, with
  issuer, audience and algorithm pinned (`api/security.py`). Clinical endpoints
  require a clinician role. `AUTH_MODE=disabled` exists only for local
  development and is reported by `/health`; `current_principal` logs a warning
  the first time it is used.
- **Audit:** append-only `audit_events` table. Each row stores `prev_hash` and
  `entry_hash` over (event id, timestamp, actor, role, action, patient ref,
  payload, prev hash). No update or delete helpers exist. Retention archives a
  prefix to JSONL and writes an anchor row containing the archive digest and the
  pruned head hash so verification survives the gap.
- **Privacy:** `patient_ref` is the SHA-256 of the per-request prediction UUID.
  No name, MRN or raw identifier is stored.

## Consequences

- Verification is O(n) over the retained window and exposed at `/audit/verify`.
- Deletion is possible only through `scripts/audit_retention.py`, which is
  auditable by design.
- Real identity-provider integration still requires configuring JWKS/issuer; the
  code verifies tokens, it does not issue them.
