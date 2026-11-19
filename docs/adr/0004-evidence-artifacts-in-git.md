# ADR 0004 — Evidence artifacts live in git, not only in DVC

**Status:** accepted

## Context

`reports/eval_<run_id>.json` and `docs/MODEL_CARD.md` were DVC outputs. With no
DVC remote configured, that meant a fresh clone had no evidence at all, and
DVC refuses a git-tracked path as an output anyway.

## Decision

- The evaluation report and the rendered model card are **committed**: they are
  small, diffable text and the whole point is review.
- `dvc.yaml` therefore declares `outs: []` for `evaluate` and `model_card`; the
  pipeline still runs in order via `deps`, but those two stages always re-run.
- `prepare` and `train_baselines` remain cached DVC stages with real outputs.

## Consequences

- `dvc repro` re-runs evaluation every time (minutes, not seconds). Accepted.
- `dvc status` is meaningful for the modelling stages and says "always run" for
  the reporting stages.
- A dataset change is still detected through `data/processed/` hashes.
