# Datasheet — UCI Diabetes 130-US Hospitals (1999–2008)

## Motivation

The dataset was created to study readmission of diabetic inpatients across 130
US hospitals. It is used here because it is public, clinically meaningful and
large enough to support patient-level validation — not because it is
representative of current practice.

## Composition

| Property | Value |
| :--- | :--- |
| Instances | 101,766 encounters, 71,518 patients |
| Analytic cohort here | 100,111 encounters / 70,436 patients (see exclusions) |
| Target | `readmitted` collapsed to "within 30 days" (11.3% positive) |
| Features | demographics, admission/discharge/disposition codes, 23 medication flags, lab results, utilisation counts, ICD-9 diagnosis codes |
| Time span | 1999–2008 |
| Geography | 130 hospitals, United States |

## Collection process

De-identified encounter records extracted from hospital systems; published by
Strack et al. (2014) on the UCI Machine Learning Repository. There is no
prospective collection protocol and no patient consent artefact available to
this project.

## Preprocessing applied here

- Excluded discharges to hospice or death (`discharge_disposition_id` 11, 19,
  20, 21): these patients cannot be readmitted, so including them teaches the
  model a false negative class.
- Excluded 3 encounters with `gender == "Unknown/Invalid"`.
- Dropped `medical_specialty` and `weight` (>40% missing).
- Grouped raw ICD-9 diagnosis codes into chapters; dropped one-hot columns
  supported by <0.1% of training encounters.
- Split by patient (`patient_nbr`), never by row: encounters from one patient
  share history and would leak across splits.

## Uses

**Intended.** Retrospective research on readmission risk, teaching,
benchmarking, and demonstrating an end-to-end MLOps pipeline.

**Not intended.** Clinical deployment without local recalibration and external
validation; billing or insurance decisions; any use on populations outside the
cohort definition.

## Distribution and maintenance

Public, redistributable under the repository's terms. The raw file is tracked
with DVC (`data/raw/diabetic_data.csv.dvc`, SHA-256 `0689e7ec…`). It is not
updated; a real deployment needs its own data refresh and drift monitoring.

## Known biases

- Coding practice, formulary and discharge patterns from 1999–2008.
- "Unknown" race is 2.2% of the cohort; its recall (0.05) is the worst of any
  reliable group and is published rather than hidden.
- Readmission is recorded as *any* readmission: planned returns are not
  distinguished, which inflates positives in some surgical populations.
- Only diabetic encounters: nothing here generalises to other inpatient groups.

## Ethical and legal notes

De-identified public data; no re-identification attempted. Predictions must not
be used to deny care. The audit store in this project records hashed
references only, never patient identifiers.
