# ADR 0003 — Train at natural prevalence (no SMOTE)

**Status:** accepted

## Context

An 11.3% positive rate invites oversampling. The previous pipeline SMOTEd the
training split and then evaluated on synthetic mixtures, which made calibration
meaningless and threshold choices unreproducible outside the notebook.

## Decision

Keep the natural prevalence in every fold and every split. Handle imbalance with
`scale_pos_weight` (XGBoost) and the threshold policy, not by inventing patients.
Preprocessing is refitted inside each CV fold.

## Consequences

- Brier score and calibration slope are interpretable on real prevalence.
- Recall is lower than a SMOTE-trained model would report; the number is real.
- If a future deployment genuinely needs cost-sensitive training, that becomes a
  new ADR with its own evaluation, not a silent pipeline default.
