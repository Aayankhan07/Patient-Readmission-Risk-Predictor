# ADR 0001 — Split by patient, not by encounter

**Status:** accepted

## Context

The dataset has 101,766 encounters for 71,518 patients. A patient with several
admissions appears many times, and their rows share demographics, diagnoses and
utilisation history. A random row split therefore puts the same patient in train
and test, and the holdout measures memorisation rather than generalisation.

## Decision

Use `GroupShuffleSplit` on `patient_nbr` for the 70/15/15 split and assert zero
patient overlap after splitting (`src/data/preprocessor.py`). Cross-validation
uses `StratifiedGroupKFold` on the same column.

## Consequences

- Holdout numbers are lower than a row split would produce, and that is the
  point: PR-AUC 0.183 rather than an inflated figure.
- The split is asserted in code, so a regression fails loudly at prepare time.
- Any future dataset without a patient identifier cannot use this split and
  needs a documented alternative.
