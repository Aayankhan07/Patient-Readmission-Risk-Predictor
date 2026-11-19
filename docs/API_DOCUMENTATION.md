# API reference

Generated from the live FastAPI schema by `python -m scripts.render_api_docs`.
Do not edit by hand: change the route or the Pydantic model, then regenerate.
`--check` fails when this file is out of date, and CI runs it.

- Base URL: `http://localhost:8000` (the frontend proxies it server-side)
- Auth: bearer JWT unless `AUTH_MODE=disabled`. Clinical endpoints require a
  `clinician` role; `GET /health/live` stays open for the orchestrator.
- Every response that depends on the model carries `model_version`, so a score
  can be traced to a registry version.

## `GET /audit`

List Audit Events

Returns the newest audit events, newest first.

Read-only: there is no endpoint that mutates or deletes audit rows.

Requires a bearer token with the clinician role.

| Parameter | In | Type | Required | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `limit` | query | `integer` | no | — |
| `before_seq` | query | `integer` or `null` | no | — |

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | `AuditResponse` |
| `422` | Validation Error | `HTTPValidationError` |

## `GET /audit/verify`

Verify Audit Chain

Recomputes the hash chain and reports the first broken link.

Requires a bearer token with the clinician role.

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | `AuditVerifyResponse` |

## `GET /explain/{patient_id}`

Explain Prediction

Retrieves the background-calculated explanations.

Returns 202 while pending, 200 with the payload when complete, 503 when the
explanation circuit is open and the score is still valid.

| Parameter | In | Type | Required | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `patient_id` | path | `string` | yes | — |

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | `ExplainResponse` |
| `202` | Explanation is still being computed. | `ExplainPending` |
| `422` | Validation Error | `HTTPValidationError` |
| `503` | Explanation circuit is open; retry after the cooldown. | — |

## `GET /fairness`

Get Fairness

Returns holdout subgroup metrics for the served model.

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | `FairnessResponse` |

## `GET /health`

Health Check

Checks the health of the serving API and reports model lineage.

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | — |

## `GET /health/ready`

Readiness

Ready to serve traffic: model and preprocessor loaded.

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | — |

## `GET /models`

Get Models

Returns details of registered and logged models from MLflow.

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | `ModelsResponse` |

## `POST /outcomes`

Submit Outcome

Records whether a scored encounter was readmitted within 30 days.

This is the join that makes calibration monitoring possible: scores are
stored at prediction time, outcomes arrive later, and the monitoring job
compares predicted probability with observed rate.

Requires a bearer token with the clinician role.

Request body: `OutcomeRequest`.

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | `OutcomeResponse` |
| `422` | Validation Error | `HTTPValidationError` |

## `POST /predict`

Predict Readmission

Scores one patient and queues the per-patient explanation.

Requires a bearer token with the clinician role.

Request body: `PatientInput`.

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | `PredictionResponse` |
| `422` | Validation Error | `HTTPValidationError` |

## `POST /predict/batch`

Predict Batch

Scores a roster in one vectorised pass with per-row error reporting.

Requires a bearer token with the clinician role.

Request body: `BatchRequest`.

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | `BatchResponse` |
| `422` | Validation Error | `HTTPValidationError` |

## `GET /predictions/{patient_id}`

Get Stored Prediction

Returns a past score by its opaque reference, for deep links.

The reference is the UUID minted at scoring time, never a patient
identifier, and the store only holds its hash.

Requires a bearer token with the clinician role.

| Parameter | In | Type | Required | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `patient_id` | path | `string` | yes | — |

| Status | Meaning | Body |
| :--- | :--- | :--- |
| `200` | Successful Response | `StoredPrediction` |
| `422` | Validation Error | `HTTPValidationError` |

## Schemas

#### `AuditResponse`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `events` | array of `AuditEvent` | yes | — |
| `next_before_seq` | `integer` or `null` | no | — |

#### `HTTPValidationError`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `detail` | array of `ValidationError` | no | — |

#### `AuditVerifyResponse`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `verified` | `boolean` | yes | — |
| `events` | `integer` | yes | — |
| `anchors` | `integer` | yes | — |
| `head` | `string` or `null` | no | — |
| `broken` | `object` or `null` | no | — |

#### `ExplainResponse`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `patient_id` | `string` | yes | — |
| `shap_values` | `object` | yes | — |
| `top_risk_factors` | array of `string` | yes | — |
| `base_value` | `number` | yes | — |
| `lime_html` | `string` | yes | — |

#### `ExplainPending`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `status` | `string` | yes | — |
| `patient_id` | `string` | yes | — |

#### `FairnessResponse`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `generated_at` | `string` or `null` | no | — |
| `report_path` | `string` | yes | — |
| `model` | `string` | yes | — |
| `run_id` | `string` or `null` | no | — |
| `git_sha` | `string` or `null` | no | — |
| `dataset_sha256` | `string` or `null` | no | — |
| `holdout_n` | `integer` or `null` | no | — |
| `holdout_prevalence` | `number` or `null` | no | — |
| `slices` | array of `SliceSummary` | yes | — |
| `caveats` | array of `string` | yes | — |

#### `ModelsResponse`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `models` | array of `ModelInfo` | yes | — |

#### `OutcomeRequest`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `prediction_id` | `string` | yes | The patient_id returned by /predict for this encounter. |
| `readmitted_30d` | `boolean` | yes | — |
| `source` | `string` | no | Default: `manual`. |

#### `OutcomeResponse`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `patient_ref` | `string` | yes | — |
| `recorded` | `boolean` | yes | — |

#### `PatientInput`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `age` | `string` | no | Age bracket of the patient (e.g. [50-60), [60-70)) Default: `[60-70)`. |
| `time_in_hospital` | `integer` | no | Time spent in hospital in days Default: `3`. |
| `num_procedures` | `integer` | no | Number of non-lab procedures during encounter Default: `1`. |
| `num_medications` | `integer` | no | Number of distinct medications prescribed Default: `15`. |
| `number_diagnoses` | `integer` | no | Number of diagnoses entered in system Default: `9`. |
| `A1Cresult` | `string` | no | A1C lab result (e.g. None, Normal, >7, >8) Default: `None`. |
| `insulin` | `string` | no | Insulin prescription status (e.g. No, Steady, Up, Down) Default: `No`. |
| `diabetesMed` | `string` | no | Whether any diabetic medication was prescribed (Yes, No) Default: `No`. |
| `race` | `string` | no | Default: `Caucasian`. |
| `gender` | `string` | no | Default: `Female`. |
| `admission_type_id` | `integer` | no | Default: `1`. |
| `discharge_disposition_id` | `integer` | no | Default: `1`. |
| `admission_source_id` | `integer` | no | Default: `7`. |
| `payer_code` | `string` | no | Default: `?`. |
| `medical_specialty` | `string` | no | Default: `?`. |
| `num_lab_procedures` | `integer` | no | Default: `40`. |
| `number_outpatient` | `integer` | no | Default: `0`. |
| `number_emergency` | `integer` | no | Default: `0`. |
| `number_inpatient` | `integer` | no | Default: `0`. |
| `diag_1` | `string` | no | Default: `250.xx`. |
| `diag_2` | `string` | no | Default: `428`. |
| `diag_3` | `string` | no | Default: `276`. |
| `max_glu_serum` | `string` | no | Default: `None`. |
| `metformin` | `string` | no | Default: `No`. |
| `repaglinide` | `string` | no | Default: `No`. |
| `nateglinide` | `string` | no | Default: `No`. |
| `chlorpropamide` | `string` | no | Default: `No`. |
| `glimepiride` | `string` | no | Default: `No`. |
| `acetohexamide` | `string` | no | Default: `No`. |
| `glipizide` | `string` | no | Default: `No`. |
| `glyburide` | `string` | no | Default: `No`. |
| `tolbutamide` | `string` | no | Default: `No`. |
| `pioglitazone` | `string` | no | Default: `No`. |
| `rosiglitazone` | `string` | no | Default: `No`. |
| `acarbose` | `string` | no | Default: `No`. |
| `miglitol` | `string` | no | Default: `No`. |
| `troglitazone` | `string` | no | Default: `No`. |
| `tolazamide` | `string` | no | Default: `No`. |
| `examide` | `string` | no | Default: `No`. |
| `citoglipton` | `string` | no | Default: `No`. |
| `glyburide-metformin` | `string` | no | Default: `No`. |
| `glipizide-metformin` | `string` | no | Default: `No`. |
| `glimepiride-pioglitazone` | `string` | no | Default: `No`. |
| `metformin-rosiglitazone` | `string` | no | Default: `No`. |
| `metformin-pioglitazone` | `string` | no | Default: `No`. |
| `change` | `string` | no | Default: `No`. |

#### `PredictionResponse`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `patient_id` | `string` | yes | — |
| `risk_score` | `number` | yes | — |
| `risk_tier` | `string` | yes | — |
| `model_version` | `string` | yes | — |
| `inference_ms` | `number` | yes | — |
| `threshold` | `number` or `null` | no | — |
| `calibrated` | `boolean` | no | Default: `False`. |

#### `BatchRequest`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `patients` | array of `object` | yes | Patient objects; at most 1000 per request. |
| `request_id` | `string` or `null` | no | Caller-supplied correlation id, echoed in the response. |

#### `BatchResponse`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `request_id` | `string` | yes | — |
| `model_version` | `string` | yes | — |
| `threshold` | `number` | yes | — |
| `scored` | `integer` | yes | — |
| `failed` | `integer` | yes | — |
| `results` | array of `BatchRowResult` | yes | — |

#### `StoredPrediction`

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `seq` | `integer` | yes | — |
| `patient_ref` | `string` | yes | — |
| `recorded_at` | `string` | yes | — |
| `actor` | `string` | yes | — |
| `actor_role` | `string` | yes | — |
| `entry_hash` | `string` | yes | — |
| `risk_score` | `number` | yes | — |
| `risk_tier` | `string` | yes | — |
| `model_version` | `string` | yes | — |
| `inference_ms` | `number` or `null` | no | — |
| `features` | `object` | no | — |
