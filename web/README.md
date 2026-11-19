# PRRP web (`web/`)

Next.js App Router frontend for the PRRP API. It replaces the Streamlit
dashboard without dropping the evidence habits of the P0 work: every number on
screen comes from the API or from the evaluation report the API serves.

## Run

The FastAPI service must be running first (from the repository root):

```bash
source venv/Scripts/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Then:

```bash
cd web
npm install
PRRP_API_URL=http://127.0.0.1:8000 npm run dev
```

`PRRP_API_URL` is read on the server only. The browser talks to same-origin
`/api/*` route handlers, never to FastAPI directly, so the API address is not
shipped to clients.

## Checks

```bash
npm run typecheck   # tsc --noEmit, strict
npm test            # vitest: risk presentation, CSV validation, risk card
npm run build       # production build
```

## Contract

`lib/schema.ts` is generated from the API's OpenAPI document. Regenerate it
whenever a Pydantic model or route changes:

```bash
PRRP_PYTHON=../venv/Scripts/python npm run sync:contract
```

A schema change that breaks a page becomes a type error here instead of a
runtime surprise.

## What this app does not do yet

- No authentication: the API has no session model until P1 item 7. Do not
  expose it to an untrusted network.
- Bulk scoring fans out to `POST /predict` server-side (bounded concurrency,
  per-row partial failure) until `POST /predict/batch` exists (P1 item 8).
- Drift is not monitored; the Fairness page says so instead of rendering a
  placeholder report.
- Streamlit is still present for the side-by-side cutover window; deleting it
  waits for parity on authentication and the batch endpoint.
