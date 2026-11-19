# TRIPOD+AI checklist — 30-day readmission model

TRIPOD+AI (Collins et al., 2024) is the reporting standard for prediction models
that use artificial intelligence. This is a *reporting* checklist, not a
regulatory approval: it says what has to be documented and where it is
documented here.

Status codes: **yes** (documented), **partial** (documented with a limitation),
**no** (not done, with the reason).

| # | Item | Status | Where / why |
| :-- | :--- | :--- | :--- |
| 1 | Title identifies model, target, population | yes | `README.md`, this document |
| 2 | Structured abstract | partial | `README.md` status block |
| 3 | Background and rationale | yes | `PROJECT_REVIEW.md` §1, `README.md` |
| 4 | Objectives and intended use | yes | `docs/MODEL_CARD.md` §5, `/about` page |
| 5 | Data sources | yes | UCI *Diabetes 130-US hospitals* (1999–2008), `docs/DATASHEET.md` |
| 6 | Study dates and setting | yes | 1999–2008, 130 US hospitals, retrospective |
| 7 | Eligibility and cohort flow | yes | `data/processed/cohort_report.json`, model card §2 |
| 8 | Outcome definition | yes | Any readmission within 30 days (planned readmissions not distinguished) |
| 9 | Predictors | yes | 67 features after encoding; raw ICD-9 grouped by chapter |
| 10 | Sample size and events per variable | partial | 100,111 encounters, 11,357 events; EPV not formally targeted |
| 11 | Missing data handling | yes | Columns >40% missing dropped; `?` imputed; documented in `src/data/preprocessor.py` |
| 12 | Data preprocessing and coding | yes | `src/data/preprocessor.py`; vocabulary fitted on training patients only |
| 13 | Model type and hyperparameters | yes | `params.yaml`, MLflow runs |
| 14 | Model development and validation | yes | Patient-level 70/15/15; 5-fold patient-grouped CV |
| 15 | Performance measures | yes | PR-AUC primary (11.3% prevalence), ROC-AUC, Brier, calibration slope/intercept |
| 16 | Uncertainty | yes | 95% percentile bootstrap intervals in `reports/eval_*.json` |
| 17 | Calibration | yes | Platt scaling on validation; calibration-by-group in the report |
| 18 | Threshold selection | yes | Maximise recall subject to precision floor (0.231), stored with the model |
| 19 | Fairness / subgroup performance | yes | race, gender, age with a 30-patient reliability floor; gate in `src/evaluation/fairness_gate.py` |
| 20 | Model comparison | yes | Majority baseline, LR, XGBoost, and LACE bedside baseline |
| 21 | Model interpretability | yes | SHAP and LIME per patient; quality measured in `scripts/evaluate_explanations.py` |
| 22 | Risk of bias | partial | Retrospective, single health system, no prospective validation |
| 23 | Limitations | yes | Model card §5 |
| 24 | Clinical applicability | partial | Intended-use statement below; no prospective study |
| 25 | Reproducibility | yes | `dvc repro`, `requirements.lock`, lineage tags in `/health` |
| 26 | Code and data availability | yes/partial | Code in repository; raw data via DVC (no remote configured in this workspace) |
| 27 | Funding and conflicts | no | None to declare; not applicable to a portfolio project |

## Intended use

A discharge-planning prompt: it ranks diabetic inpatients by the model's
estimated probability of readmission within 30 days so a care team can decide
where to spend follow-up capacity. It is **not** a diagnosis, not a discharge
decision, not a triage rule, and not a substitute for the clinical chart.

## Contraindications

- Patients outside the cohort definition: non-diabetic admissions, hospice or
  death discharges, invalid gender records (all excluded from training).
- Settings whose coding practice differs from 1999–2008 US hospitals, where the
  ICD-9 chapters and medication flags mean something different.
- Any use as the sole basis for denying or rationing care.
- Paediatric use: the training cohort is overwhelmingly adult (`[0-10)` has 28
  holdout encounters and is marked unreliable).

## Subgroup error analysis

Holdout recall by race ranges from 0.05 ("Unknown", n=322) to 0.259
(AfricanAmerican, n=2,770); the reliable-group equal-opportunity gap is 0.209.
By age the gap is 0.108, by gender 0.015. These are published on `/fairness`
and in the model card; the promotion gate tolerates 0.25 today, which is too
loose for deployment and is documented as provisional in `params.yaml`.

## Comparison against a bedside score

`src/evaluation/lace.py` computes a LACE score (comorbidity proxied by
`number_diagnoses`, documented) and the harness reports its holdout PR-AUC and
ROC-AUC next to the model's. A model that does not beat the score already in use
has no reason to be deployed.
