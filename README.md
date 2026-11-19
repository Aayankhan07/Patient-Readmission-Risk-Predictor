# 🏥 Patient Readmission Risk Predictor (PRRP)

[![CI](https://github.com/Aayankhan07/Patient-Readmission-Risk-Predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Aayankhan07/Patient-Readmission-Risk-Predictor/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-000000?style=flat&logo=nextdotjs)](https://nextjs.org)
[![DVC](https://img.shields.io/badge/DVC-9CF?style=flat&logo=data-version-control)](https://dvc.org)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow)](https://mlflow.org)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python)](https://www.python.org)

> ### ⚠️ Project status: research prototype on the real UCI cohort
> `data/raw/diabetic_data.csv` is the full UCI *Diabetes 130-US hospitals* dataset (101,766 encounters, DVC-tracked); it is no longer a 100-row sample. Models are trained on a **patient-level** 70/15/15 split (no patient appears in two splits), with 30-day readmission (11.3% of encounters) as the target, Platt-calibrated probabilities, and a decision threshold chosen from an explicit precision floor rather than the default 0.5.
>
> Measured evidence lives in **[docs/MODEL_CARD.md](docs/MODEL_CARD.md)** and `reports/eval_<run_id>.json`, both generated from artifacts. This is **not** a clinical validation: the model is retrospective, single-health-system, and has never been deployed or prospectively evaluated.
>
> A full evidence-based audit — verified findings, partially built features, defects with file references, and a prioritised roadmap — is in **[PROJECT_REVIEW.md](PROJECT_REVIEW.md)**. Read it before quoting any number from this project.
>
> Reproduce the evidence:
> ```bash
> python -m src.data.preprocessor      # cohort filters + patient-level split
> python -m scripts.train_baselines    # majority/LR/XGB + calibration + threshold
> python -m scripts.run_evaluation     # cross-validation, bootstrap CIs, subgroups
> python -m scripts.render_model_card  # regenerate MODEL_CARD.md + governance tables
> ```

🏥 **Patient Readmission Risk Predictor (PRRP)** is an end-to-end Machine Learning platform designed to predict the likelihood of diabetic patients being readmitted to the hospital within 30 days of discharge. 

The platform implements a comparative model selection process between a classical ML family (Logistic Regression, Random Forest, XGBoost, and the Stacking Classifier ensemble) and a deep learning artificial neural network (ANN). Runs, parameters, artifacts, and metrics are tracked via **MLflow**, data pipelines are orchestrated using **DVC**, explanation payloads (SHAP & LIME) are handled asynchronously via a **FastAPI** backend with a **Redis** cache layer, and audit assessments are logged in a compliance **SQLite** database. These results are served by a Next.js clinician frontend that reads only the API contract.

---

## 1. System Architecture & Information Flow

The platform is fully containerized and orchestrated via Docker Compose:

```
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │                              DOCKER COMPOSE NETWORK                                    │
 │                                                                                        │
 │  ┌───────────────────────┐          ┌─────────────────────┐      ┌──────────────────┐  │
 │  │                       │          │                     │      │                  │  │
 │  │  Streamlit Dashboard  │ ───────▶ │  FastAPI Web App    │ ───▶ │  MLflow Server   │  │
 │  │  (Clinician View)     │          │  (Port 8000)        │      │  (Port 5000)     │  │
 │  │  - Score Patient      │          │                     │      │                  │  │
 │  │  - Bulk CSV Upload    │          │  - Background Queue │      └──────────┬───────┘  │
 │  │  - Model Leaderboard  │          │  - SQLite Audit Logs│                 │          │
 │  │  (Port 8501)          │          │                     │                 │          │
 │  │                       │          └──────────┬──────────┘                 │          │
 │  └───────────▲───────────┘                     │                            │          │
 │              │                                 ▼                            ▼          │
 │              │                      ┌─────────────────────┐      ┌──────────────────┐  │
 │              │                      │                     │      │                  │  │
 │              └───────────────────── │    Redis Cache      │      │  Artifact Store  │  │
 │                                     │    (Port 6379)      │      │  /app/mlruns/    │  │
 │                                     │                     │      │                  │  │
 │                                     └─────────────────────┘      └──────────────────┘  │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

### 🔁 End-to-End System Dataflow
```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Clinician (Dashboard)
    participant Streamlit as Streamlit Frontend
    participant API as FastAPI Router
    participant Loader as ModelState Singleton
    participant Pre as ReadmissionPreprocessor
    participant SHAP as SHAP Explainer Wrapper
    participant LIME as LIME Explainer Wrapper
    participant Registry as MLflow Tracking Server

    Clinician->>Streamlit: Click "Calculate Risk & Explain"
    Note over Streamlit: Read inputs (Age, Medications, Lab Results)
    Streamlit->>API: HTTP POST /predict {patient_payload}
    
    API->>Loader: Check model status
    API->>Pre: transform(df_raw)
    Note over Pre: Impute missing values,<br/>apply scaling & one-hot encoding
    Pre-->>API: df_preprocessed
    
    API->>Loader: predict_proba(df_preprocessed)
    Note over Loader: Run forward-pass inference<br/>on the active champion model
    Loader-->>API: risk_score (float)
    
    Note over API: Store df_raw and df_preprocessed<br/>in Redis cache under patient ID
    API-->>Streamlit: JSON {patient_id, risk_score, risk_tier, inference_ms}
    Streamlit->>Clinician: Render Risk Metric Card & Dial (Teal/Amber/Red)
    
    Streamlit->>API: HTTP GET /explain/{patient_id}
    API->>Loader: Retrieve cached df_preprocessed & X_background
    
    API->>SHAP: explain_patient_shap(model, X_background, df_preprocessed)
    Note over SHAP: Initialize Tree/Linear/Deep Explainer,<br/>calculate feature-wise SHAP values
    SHAP-->>API: shap_values (dict), base_value (float)
    
    API->>LIME: explain_patient_lime(model, X_background, df_preprocessed)
    Note over LIME: Wrap model predict function,<br/>fit tabular local explainer
    LIME-->>API: lime_html (HTML string)
    
    API-->>Streamlit: JSON {shap_values, top_factors, base_value, lime_html}
    Note over Streamlit: Render interactive Plotly SHAP chart<br/>and LIME explanation iframe
    Streamlit->>Clinician: Display Diagnostics charts
```

## 🚀 Documentation & Quick Navigation
* 📚 **[Project Documentation Hub](docs/README.md)**: Complete guide index including Architecture, API Specs, Data Pipeline, Model Governance, Deployment, and Clinical Manual.
* 🔎 **[Technical Audit & Roadmap](PROJECT_REVIEW.md)**: Independent review with verified metrics, partially built features, known defects and a prioritised improvement plan.
* 📈 **[Model Card & Fairness Audits](docs/MODEL_GOVERNANCE.md)**: Clinical intended use, recorded run metrics, sample sizes, and ethical limitations. The generated, artifact-backed card is **[docs/MODEL_CARD.md](docs/MODEL_CARD.md)**.
* ☁️ **[Cloud Deployment & Infrastructure (IaC)](docs/DEPLOYMENT_GUIDE.md)**: Setup guide and the partial Terraform configuration (`main.tf`) for Google Cloud Run.

### 🛡️ Robust Model Loading & Fallback Strategy
When the FastAPI server starts, its lifecycle manager (`lifespan`) initializes a singleton `ModelState` that handles model resolving automatically, following a strict fallback sequence:
1. **MLflow Production Registry**: Attempts connection to `http://mlflow:5000` to fetch the model version assigned the **`champion`** alias for the registry model `readmission_champion`.
2. **Local Runs Directory Scanning**: If the MLflow server is offline, empty, or lacks a champion alias, it scans the `/app/mlruns` directory (bound to host `./mlruns`), filters for all runs containing `pr_auc`, sorts them in descending order, and loads the best run as a local champion.
3. **Automated Fallback Training**: If no runs are found locally, the server dynamically generates synthetic training data, fits a `ReadmissionPreprocessor`, trains a baseline `LogisticRegression` model, and loads it. **This ensures the API remains fully functional and robust even in a completely fresh sandbox.**

---

## 2. Directory Structure

```
.
├── api/                       # FastAPI serving layer
│   ├── routes/                # Endpoint routers (health, predict, explain)
│   ├── schemas/               # Pydantic request and response schemas
│   ├── utils/                 # Logging and compliance utilities (audit.py)
│   ├── main.py                # FastAPI entrypoint and lifespan management
│   └── model_loader.py        # ModelState singleton, Redis client & MLflow loading fallback logic
├── web/                       # Next.js clinician frontend (App Router)
│   ├── app/                   # score, bulk, models, fairness, audit and about routes
│   ├── components/            # Panels, tables, charts, navigation
│   └── lib/                   # Contract types, server-side API client, CSV validation
├── data/                      # Dataset repository
│   ├── raw/                   # Raw input clinical CSV
│   └── processed/             # Patient-level splits, natural prevalence (no SMOTE)
├── docker/                    # Containerization assets
│   ├── Dockerfile.api         # FastAPI container
│   ├── Dockerfile.web         # Next.js container
│   └── Dockerfile.mlflow      # MLflow server container
├── docs/                      # Comprehensive documentation hub (Architecture, API, Pipeline, Models, Deployment)
├── models/                    # Serialized local preprocessor models
├── scripts/                   # Model training and orchestration pipelines
│   ├── promote_champion.py    # Script to register and promote the champion in MLflow
│   └── train_all.py           # Master training & evaluation script
├── src/                       # Core ML package modules
│   ├── data/                  # Loader, preprocessor, and splitter modules
│   ├── evaluation/            # Custom metrics and plot generators
│   ├── explainability/        # SHAP and LIME explainer wrappers
│   ├── models/                # Classical estimators, ANN builder, and Optuna tuner
│   └── utils/                 # Parameter configuration loaders
├── tests/                     # Unit test suite
├── docker-compose.yml         # Container orchestrator (spins up Redis, API, MLflow, Dashboard)
├── dvc.yaml                   # Data version control pipeline stages
├── params.yaml                # Global parameters (data splits, model parameters, networks)
└── requirements.txt           # Main python dependency manifest
```

---

## 3. Local Setup & Execution

### 3.1 Setup Virtual Environment
Ensure you have Python 3.10+ installed:
```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate      # On Windows
source venv/bin/activate   # On Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 3.2 Execute DVC Pipeline
Data preprocessing, feature engineering, and model training steps are versioned and structured as reproducible stages in `dvc.yaml`. Run the pipeline using:
```bash
# Execute the entire machine learning pipeline
dvc repro

# Visualize the pipeline stages
dvc dag
```

The pipeline defines the P0 evidence stages plus the legacy comparison stages:
1. **`prepare`**: Loads `data/raw/diabetic_data.csv`, applies the cohort filters (hospice/death discharges, invalid gender, >40% missing columns), splits **by patient** (70/15/15, `GroupShuffleSplit` on `patient_nbr`, zero patient overlap), fits the `ReadmissionPreprocessor`, and saves the splits and reports under `data/processed/`.
2. **`train_baselines`**: Trains the majority-class reference, logistic regression and XGBoost on the natural 11.3% prevalence (no SMOTE), fits a Platt calibrator, chooses the decision threshold under the precision-floor policy, registers the champion and writes `models/serving_metadata.json` + `models/calibrator.pkl`.
3. **`evaluate`**: Runs 5-fold patient-grouped cross-validation, bootstrap confidence intervals, holdout calibration and subgroup metrics, writing `reports/eval_<run_id>.json`.
4. **`model_card`**: Renders `docs/MODEL_CARD.md` and the governance performance tables from the reports and serving metadata.

`train_classical` (LR/RF/XGB/Stacking) and `train_ann` remain available as legacy comparison stages; their metrics are not used as evidence because they are not part of the patient-level evaluation harness.

---

## 4. Run the Model Training Pipeline (Custom Flags)

The master training script allows for custom options bypass and hyperparameter search via **Optuna**:
```bash
# Fast training with default parameters in params.yaml
python -m scripts.train_all

# Hyperparameter optimization (Tuning 10 Optuna trials per model family)
python -m scripts.train_all --tune --trials 10
```

### Hyperparameter Configurations (`params.yaml`)
Parameters are controlled globally from [params.yaml](params.yaml). You can tweak model properties directly:
* **`data`**: Set validation and test split ratios.
* **`models`**: Configure penalty criteria, estimators, and class imbalance handling (`scale_pos_weight` for XGBoost).
* **`ann`**: Adjust network structure (neurons, dropout rates) and training constraints (epochs, batch size, learning rates, patience limits).

---

## 5. Running the Serving Architecture

### 5.1 Run with Docker Compose (Recommended)
Build and spin up Redis, MLflow, FastAPI and the Next.js frontend within a virtual network using:
```bash
docker compose up --build
```
* **Clinician UI (Next.js)**: `http://localhost:3000`
* **FastAPI Docs UI**: `http://localhost:8000/docs`
* **MLflow Tracking UI**: `http://localhost:5000`
* **Redis Caching Container**: `localhost:6379` (Internal service port)

### 5.2 Start Services Standalone
If you prefer running services directly on your host:

1. **Start Redis Server locally** (ensure a Redis server is listening on port 6379).
2. **Start MLflow Tracking Server:**
   ```bash
   mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
   ```
3. **Start FastAPI Service:**
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```
4. **Start the clinician UI:**
   ```bash
   cd web && npm install && PRRP_API_URL=http://127.0.0.1:8000 npm run dev
   ```

---

## 6. API Reference

### `GET /health`
Validates model status, preprocessor status, and system health.
* **Response:**
  ```json
  {
    "status": "ok",
    "model_loaded": true,
    "preprocessor_loaded": true,
    "auth_mode": "disabled",
    "registry_version": "13",
    "model_version": "xgboost@f235bc50",
    "cache": { "backend": "memory", "size": 0 }
  }
  ```

### `GET /models`
Retrieves a list of all logged runs and registered models in MLflow, sorted by `pr_auc` descending.
* **Response:**
  ```json
  {
    "models": [
      {
        "name": "Keras Ann",
        "stage": "Production",
        "pr_auc": 1.0,
        "roc_auc": 1.0,
        "f1": 0.0,
        "accuracy": 0.933,
        "is_champion": true
      }
    ]
  }
  ```

### `POST /predict`
Scores a patient's risk profile, registers background tasks to perform SHAP and LIME computations, and logs the assessment in the HIPAA audit database.
* **Request Body Example:**
  ```json
  {
    "age": "[60-70)",
    "time_in_hospital": 5,
    "num_procedures": 2,
    "num_medications": 14,
    "number_diagnoses": 7,
    "A1Cresult": ">8",
    "insulin": "Steady",
    "diabetesMed": "Yes"
  }
  ```
* **Response Example:**
  ```json
  {
    "patient_id": "8f8303d9-9abf-4be1-987d-419b4ea4e857",
    "risk_score": 0.68,
    "risk_tier": "high",
    "model_version": "keras_ann_run_8f8303d9",
    "inference_ms": 12.45
  }
  ```

### `GET /explain/{patient_id}`
Retrieves background-calculated LIME and SHAP visual explanations from the Redis cache. Returns a `202 Accepted` status if the task is still running, or `200 OK` with the complete payload when done.
* **Response Example (Completed):**
  ```json
  {
    "patient_id": "8f8303d9-9abf-4be1-987d-419b4ea4e857",
    "shap_values": {
      "time_in_hospital": 0.12,
      "num_medications": -0.04
    },
    "top_risk_factors": ["time_in_hospital", "number_diagnoses", "insulin"],
    "base_value": 0.42,
    "lime_html": "<html>...</html>"
  }
  ```

---

## 7. Clinician frontend (`web/`)

The Next.js app in [`web/`](web/README.md) reads the FastAPI contract and keeps every number API-sourced:

```bash
source venv/Scripts/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000   # terminal 1

cd web && npm install
PRRP_API_URL=http://127.0.0.1:8000 npm run dev       # terminal 2 → http://localhost:3000
```

The browser never calls FastAPI directly: server components and same-origin `/api/*` route handlers proxy it, and `PRRP_API_URL` stays server-side. `web/lib/schema.ts` is generated from `/openapi.json` (`npm run sync:contract`), so a schema change fails the typecheck instead of the page.

Every score returns an opaque reference and the risk card links to
`/score/<reference>`, which reloads the stored assessment from
`GET /predictions/{reference}` — a deep link that never carries a patient
identifier. LCP on `/score` is 268 ms against a 2,500 ms budget.

Pages:

1. **Score (`/score`)** — clinical inputs, a risk card with the served threshold shown separate from the presentation bands, a what-if sandbox, and the SHAP/LIME panels fetched from `/explain/{id}`.
2. **Bulk (`/bulk`)** — CSV upload validated server-side, then scored by `POST /predict/batch`; per-row failures are reported by line number and the scored CSV is downloadable.
3. **Models (`/models`)** — leaderboard from `/models`, with the champion and its provenance tags.
4. **Fairness & Drift (`/fairness`)** — subgroup metrics and the drift report, including the reliability floor and the calibration gap.
5. **Audit trail (`/audit`)** — newest 50 hash-chained events plus chain verification.
6. **About (`/about`)** — intended use, limitations and the model card summary.

Set `AUTH_REQUIRED=1` to gate every page behind `/signin`; the session token is kept in an httpOnly cookie and forwarded to FastAPI as a bearer credential.

---

## 8. Run Unit Tests & CI/CD

```bash
pytest tests/ -q --cov=src            # 99 tests, 83% of src/ (gate: 80%)
cd web && npm run lint && npm run typecheck && npm test
npm run test:e2e                      # Playwright: 5 clinical flows + LCP budget
```

The browser suite needs the API on `:8000` and the app on `:3000`. The
signed-out redirect test runs when the app starts with `AUTH_REQUIRED=1`.

### GitHub Actions CI Workflow
The workflow at [.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push and pull request to `main`:
1. **python** — install, `ruff check`, `pytest` with a coverage gate, `scripts.check_fairness_gate`, and `dvc repro --dry`.
2. **web** — `npm ci`, typecheck, unit tests, production build.
3. **images** — builds the API and web images and fails on HIGH/CRITICAL Trivy findings.
