# 🏥 Patient Readmission Risk Predictor (PRRP) - Documentation Index

This directory provides access to the complete documentation suite for the **Patient Readmission Risk Predictor (PRRP)** platform.

> [!NOTE]
> The primary documentation repository is located in the **[`docs/`](../docs/README.md)** directory. Below are direct links to all documentation resources:

---

## 📚 Quick Documentation Links

- 🏗️ **[System Architecture](../docs/ARCHITECTURE.md)**: Microservices design, container network, and 3-stage dynamic fallback lifecycle.
- 🔌 **[API Reference](../docs/API_DOCUMENTATION.md)**: OpenAPI REST endpoints, Pydantic JSON schemas, background XAI workers, and Redis caching.
- 📊 **[Data Engineering & DVC Pipeline](../docs/DATA_PIPELINE.md)**: Preprocessing transformations (`ReadmissionPreprocessor`), SMOTE class balancing, and DVC pipeline stages.
- 🧠 **[Model Governance & Model Card](../docs/MODEL_GOVERNANCE.md)**: Stacking Classifier & ANN model specs, Optuna hyperparameter tuning, MLflow tracking, and demographic subgroup fairness audits.
- ☁️ **[Deployment Guide](../docs/DEPLOYMENT_GUIDE.md)**: Local Docker Compose setup and Terraform Cloud Run / AWS ECS infrastructure templates.
- 💻 **[Developer & Contributor Guide](../docs/DEVELOPMENT_GUIDE.md)**: Local dev setup, code formatting with Ruff/Black, `pytest` suite, and GitHub Actions CI.
- 🩺 **[Clinical User Guide](../docs/CLINICAL_USER_GUIDE.md)**: Clinician user manual for the Streamlit interactive risk scoring dashboard, SHAP/LIME interpretation, and batch CSV processing.
