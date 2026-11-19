# Contributing

## Before you start

Read `PROJECT_REVIEW.md` §10 for what is done and what is deliberately deferred.
The P0 evidence rules still apply to every change: a number in a document is
either generated from an artefact or labelled illustrative.

## Setup

```bash
python -m venv venv
source venv/Scripts/activate           # Windows; use bin/activate elsewhere
pip install -r requirements.txt
python -m src.data.preprocessor        # cohort + split + preprocessing
```

The web app is separate: `cd web && npm install`.

## Quality gates

Run these before opening a PR; CI runs the same set.

```bash
ruff check . && ruff format --check .
pytest tests/ -q --cov=src --cov-report=term-missing --cov-fail-under=80
python -m scripts.check_fairness_gate
dvc repro --dry
cd web && npm run typecheck && npm test && npm run build
```

## Changing the model

1. Change code or `params.yaml`, never a report.
2. Re-run `train_baselines` → `run_evaluation` → `check_fairness_gate` →
   `render_model_card`.
3. Commit the regenerated `reports/` and `docs/MODEL_CARD.md` **with** the code
   change, so the diff shows what moved.

## Changing the API contract

Update the Pydantic schema, then regenerate the frontend types:

```bash
cd web && PRRP_PYTHON=../venv/Scripts/python npm run sync:contract
```

A schema change that breaks a page must be fixed, not silenced with `any`.

## Commit style

Imperative subject, then a short body explaining *why*. Keep the generated
artefacts in the same commit as the change that produced them.
