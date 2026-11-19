# 🏗️ System Architecture & Design Specification

This document provides a comprehensive overview of the architecture, containerized microservices, sequence dataflows, and state management mechanisms powering the **Patient Readmission Risk Predictor (PRRP)** platform.

---

## 1. System Overview

The PRRP platform is built as a production-ready MLOps solution designed for clinical decision support. The system predicts whether a diabetic patient will be readmitted to the hospital within 30 days of discharge.

### Key Architectural Requirements:
* **Real-time Low Latency Inference**: Synchronous risk score output in $<50\text{ ms}$.
* **Asynchronous Explainable AI (XAI)**: SHAP (Shapley Additive exPlanations) and LIME (Local Interpretable Model-agnostic Explanations) metrics calculated asynchronously in background threads to avoid blocking patient scoring.
* **Fault-Tolerant Model Loading**: A 3-stage dynamic fallback strategy ensuring $100\%$ API uptime even when MLflow tracking servers are offline or empty.
* **Regulatory Compliance & Auditability**: Every clinical query is logged into an immutable SQLite compliance log.

---

## 2. Microservices Container Topology

The PRRP stack runs inside an isolated Docker network (`prrp-network`) orchestrated via `docker-compose.yml`:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               DOCKER COMPOSE NETWORK                                   │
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

### Microservice Roles

| Service Name | Port | Description | Technologies |
| :--- | :--- | :--- | :--- |
| **Next.js UI** | `3000` | Clinician frontend: scoring, what-if sandbox, SHAP/LIME panels, batch upload, fairness, audit trail. Server-rendered; never calls the API from the browser. | Next.js App Router, React, Vitest |
| **FastAPI Backend** | `8000` | High-performance REST API handling validation, preprocessing, model inference, XAI jobs, and audit database writes. | FastAPI, Pydantic, Uvicorn, Scikit-Learn |
| **Redis Cache** | `6379` | In-memory key-value store caching intermediate preprocessed patient data and XAI computation results. | Redis 7 (Alpine) |
| **MLflow Server** | `5000` | Experiment tracking, model registry, hyperparameter run comparisons, and artifact storage. | MLflow, SQLite/File Store |

---

## 3. Dynamic Model Loader & 3-Tier Fallback Lifecycle

When the FastAPI server initializes via its lifespan manager (`api/main.py`), it creates a singleton instance of `ModelState` (`api/model_loader.py`). The model resolution follows a fail-safe hierarchy:

```mermaid
flowchart TD
    Start([FastAPI Lifespan Startup]) --> Step1{1. Try MLflow Registry}
    Step1 -- Champion Found --> LoadChampion[Load Registry Champion Model]
    Step1 -- Failed / Offline --> Step2{2. Scan Local /mlruns}
    
    Step2 -- Runs Found --> SelectBestRun[Load Best Local Run by PR-AUC]
    Step2 -- Empty Directory --> Step3[3. Automated Fallback Training]
    
    Step3 --> TrainSynthetic[Generate Synthetic Data & Train Baseline Model]
    TrainSynthetic --> Ready([API Ready - Status OK])
    LoadChampion --> Ready
    SelectBestRun --> Ready
```

1. **Tier 1: MLflow Champion Registry**: Connects to `http://mlflow:5000` and attempts to fetch the model registered with alias **`champion`** under `readmission_champion`.
2. **Tier 2: Local `mlruns` Scan**: If MLflow is unreachable or unpopulated, it scans the local `./mlruns` filesystem directory, inspects all recorded runs for metric `pr_auc`, and loads the highest-performing serialized model artifact.
3. **Tier 3: Dynamic Synthetic Training**: If no model artifacts exist (e.g. on a fresh container launch without pre-built artifacts), the system automatically synthesizes a baseline dataset, fits `ReadmissionPreprocessor`, trains a regularized `LogisticRegression` model, and initializes the API. **This guarantees zero runtime downtime.**

---

## 4. End-to-End Dataflow & Sequence Diagram

The diagram below illustrates the exact sequence when a clinician calculates readmission risk and requests explanations:

```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Clinician (Dashboard)
    participant Streamlit as Streamlit Frontend
    participant API as FastAPI Router
    participant Loader as ModelState Singleton
    participant Pre as ReadmissionPreprocessor
    participant SHAP as SHAP Explainer
    participant LIME as LIME Explainer
    participant Redis as Redis Cache

    Clinician->>Streamlit: Fill Patient Form & Click "Score Risk"
    Streamlit->>API: HTTP POST /predict {patient_payload}
    
    API->>Loader: Verify Model Ready
    API->>Pre: transform(df_raw)
    Pre-->>API: df_preprocessed
    
    API->>Loader: predict_proba(df_preprocessed)
    Loader-->>API: risk_score (float)
    
    Note over API: Store preprocessed features & status 'pending' in Redis
    API-->>Streamlit: JSON {patient_id, risk_score, risk_tier, inference_ms}
    Streamlit->>Clinician: Display Risk Metric & Gauge Dial
    
    Note over API: Async Background Worker Triggered
    API->>SHAP: calculate_shap(model, df_preprocessed)
    SHAP-->>API: shap_values, base_value
    API->>LIME: calculate_lime(model, df_preprocessed)
    LIME-->>API: lime_html_iframe
    API->>Redis: Set status='completed' & store payload
    
    Streamlit->>API: HTTP GET /explain/{patient_id}
    API->>Redis: Get explanation payload
    Redis-->>API: JSON payload
    API-->>Streamlit: JSON {shap_values, top_factors, lime_html}
    Streamlit->>Clinician: Render Interactive SHAP Plotly Chart & LIME iFrame
```

---

## 5. Security & Regulatory Audit Logging

To comply with clinical auditing standards, every invocation of `/predict` triggers a write to `data/audit_logs.db` (SQLite):

- **Fields Recorded**:
  - `patient_id` (UUIDv4)
  - `timestamp` (UTC ISO 8601)
  - `risk_score` (Float 0.0 - 1.0)
  - `risk_tier` (`low`, `medium`, `high`)
  - `model_version` (Version tag or Git hash)
  - `inference_ms` (Latency in milliseconds)

Audit events are append-only and hash-chained. They can be reviewed at `/audit` in the frontend, or read from `GET /audit` (newest first) and verified with `GET /audit/verify`.
