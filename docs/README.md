# 🏥 Patient Readmission Risk Predictor (PRRP) - Documentation Hub

Welcome to the official technical documentation repository for the **Patient Readmission Risk Predictor (PRRP)** platform.

PRRP is a production-ready, end-to-end Machine Learning system designed to predict 30-day hospital readmission risks for diabetic patients. It provides real-time scoring, explainable AI (SHAP & LIME), MLflow model lifecycle governance, DVC pipeline reproducibility, and cloud-native containerized microservices.

---

## 📚 Documentation Index

Below is the complete map of project documentation available in this directory:

| Document | Description | Target Audience |
| :--- | :--- | :--- |
| 🏗️ **[System Architecture](ARCHITECTURE.md)** | End-to-end system design, container network, dataflow sequence diagrams, and fallback model loading strategy. | Software Architects, Lead Developers |
| 🔌 **[API Reference](API_DOCUMENTATION.md)** | REST API endpoints, Pydantic schemas, background XAI queue, Redis caching, and SQLite audit logging. | Backend Engineers, API Integrators |
| 📊 **[Data Engineering & DVC Pipeline](DATA_PIPELINE.md)** | Feature engineering (`ReadmissionPreprocessor`), SMOTE class balancing, dataset provenance, and DVC pipeline orchestration. | Data Engineers, ML Engineers |
| 🧠 **[Model Governance & Model Card](MODEL_GOVERNANCE.md)** | Model architectures (Stacking Classifier, XGBoost, ANN), Optuna hyperparameter tuning, MLflow tracking, clinical intended use, and subgroup fairness audits. | ML Scientists, Clinical Compliance Officers |
| ☁️ **[Deployment Guide](DEPLOYMENT_GUIDE.md)** | Local Docker Compose setup, Terraform IaC (GCP Cloud Run & AWS ECS Fargate), environment configuration, and monitoring. | DevOps, SREs, Cloud Engineers |
| 💻 **[Development Guide](DEVELOPMENT_GUIDE.md)** | Local dev environment setup, code formatting standards, testing with `pytest`, and CI/CD GitHub Actions workflows. | Software Developers, Contributors |
| 🩺 **[Clinical User Guide](CLINICAL_USER_GUIDE.md)** | User manual for clinicians and care coordinators to interact with the Streamlit dashboard, interpret SHAP/LIME charts, and upload batch CSVs. | Clinicians, Care Coordinators, Medical Staff |

---

## 🚀 Quick Navigation Matrix

```
                          ┌───────────────────────────────┐
                          │    PRRP DOCUMENTATION HUB     │
                          └───────────────┬───────────────┘
                                          │
    ┌───────────────────┬─────────────────┼─────────────────┬───────────────────┐
    ▼                   ▼                 ▼                 ▼                   ▼
┌───────────────┐ ┌───────────┐ ┌───────────────────┐ ┌────────────┐ ┌────────────────────┐
│ ARCHITECTURE  │ │   APIS    │ │   DATA PIPELINE   │ │  MODELS    │ │  DEPLOYMENT & DEV  │
│ - Containers  │ │ - FastAPI │ │ - Preprocessor    │ │ - Stacking │ │ - Docker Compose   │
│ - Fallback    │ │ - Schemas │ │ - SMOTE           │ │ - ANN      │ │ - Terraform (IaC)  │
│ - Sequence    │ │ - Redis   │ │ - DVC Orchestration│ │ - Fairness │ │ - Pytest & CI/CD   │
└───────────────┘ └───────────┘ └───────────────────┘ └────────────┘ └────────────────────┘
```

---

## 🏛️ Project Architecture Summary

The PRRP stack consists of five decoupled, containerized microservices:
1. **Streamlit Clinician Dashboard** (`:8501`): Interactive Web UI for clinicians.
2. **FastAPI Web App** (`:8000`): Asynchronous REST API serving inference, SHAP/LIME calculations, and audit logs.
3. **Redis Cache** (`:6379`): Asynchronous background queue and prediction feature caching layer.
4. **MLflow Tracking Server** (`:5000`): Metric tracking, artifact storage, and Champion Model Registry.
5. **SQLite Compliance DB**: Local audit database capturing all clinical risk queries.

---

## 🆘 Getting Help & Contributing

- For local development setup: See **[Development Guide](DEVELOPMENT_GUIDE.md)**.
- For running via Docker: See **[Deployment Guide](DEPLOYMENT_GUIDE.md)**.
- For clinical validation & fairness questions: See **[Model Governance](MODEL_GOVERNANCE.md)**.
