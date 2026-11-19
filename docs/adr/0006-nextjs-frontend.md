# ADR 0006 — Next.js replaces Streamlit

**Status:** accepted, cutover in progress

## Context

Streamlit re-executes the whole script per interaction, has no real routes (a
scored patient cannot be linked or reviewed later), no component tests, no place
for a sign-in session, and it render-inlined a 15-row fairness file and
interpolated ROC curves as if they were measurements.

## Decision

Build `web/` on Next.js App Router with server-side rendering:

- All data comes from the FastAPI service; the browser never calls it directly.
  Server components and same-origin route handlers proxy requests so
  `PRRP_API_URL` stays server-side.
- Types are generated from `/openapi.json` (`npm run sync:contract`), so a
  Pydantic change breaks the typecheck.
- Risk bands, tier wording and clinical copy live in `web/lib/risk.ts` only.
- Charts render API payloads; nothing is interpolated client-side.
- Bulk upload validates server-side and reports per-row failures.

Streamlit stays available under the `legacy` compose profile until sign-off,
then `dashboard/` and its dependencies are deleted.

## Consequences

- Two frontends during the cutover window; only one is the default in compose.
- The Next app needs Node in CI and a second image (`docker/Dockerfile.web`).
- Accessibility and routing are now testable, which they were not before.
