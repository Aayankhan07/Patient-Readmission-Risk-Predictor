# ADR 0002 — Platt calibration, then an explicit threshold policy

**Status:** accepted

## Context

The model's raw scores are not probabilities. A clinician reading "20%" must be
able to interpret it as roughly a one-in-five chance, and the operating point
cannot be the library default 0.5 when the positive rate is 11%.

## Decision

1. Fit Platt scaling on **half** the validation split (A), then choose the
   decision threshold on the other half (B). Using one split for both makes the
   calibrator look sharper in-sample and the threshold optimistic.
2. Choose the threshold by *maximise recall subject to precision ≥
   max(0.20, 2 × prevalence)* = 0.231 for this cohort. Fall back to the best F2
   point if the floor is unreachable.
3. Store the threshold and calibrator with the model (`models/serving_metadata.json`,
   `models/calibrator.pkl`) and return the threshold from `/predict`.

## Consequences

- The served threshold is 0.138, not 0.5; docs and UI must show it.
- A probability and a threshold can disagree with the "risk band" wording
  (35/65%); the bands are presentation, the threshold is the operating point.
- Isotonic was rejected: 15k validation rows are too few for a stable isotonic
  map at the top of the distribution where the threshold sits.
