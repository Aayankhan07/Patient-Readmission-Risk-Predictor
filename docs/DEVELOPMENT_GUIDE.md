# 💻 Developer & Contributor Guide

This guide outlines setup instructions, code style standards, testing protocols, and contribution workflows for developers working on the **Patient Readmission Risk Predictor (PRRP)** codebase.

---

## 1. Local Development Setup

### Prerequisites
* **Python**: `3.10` or higher
* **Git**: `2.30+`
* **Virtualenv** / **Conda**

### Step-by-Step Environment Setup

```bash
# 1. Clone the repository
git clone https://github.com/Aayankhan07/Patient-Readmission-Risk-Predictor.git
cd Patient-Readmission-Risk-Predictor

# 2. Create Python virtual environment
python -m venv venv

# Activate virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1
# Activate virtual environment (macOS/Linux)
source venv/bin/activate

# 3. Upgrade pip and install core dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Directory Structure

```
Patient-Readmission-Risk-Predictor/
├── api/                   # FastAPI backend application
│   ├── routes/            # REST API route handlers (health, predict, explain)
│   ├── schemas/           # Pydantic data validation schemas
│   ├── utils/             # Helper utilities (audit logging)
│   ├── main.py            # FastAPI entry point & lifespan manager
│   └── model_loader.py    # Singleton ModelState & fallback resolver
├── dashboard/             # Streamlit clinician UI application
│   └── app.py             # Main Streamlit layout & interactive components
├── data/                  # Local data storage (raw, processed, audit logs)
├── docs/                  # Project documentation hub
├── models/                # Serialized model preprocessors & artifacts
├── scripts/               # Training & management scripts (train_all, promote_champion)
├── src/                   # Core ML codebase
│   ├── data/              # Data loading & ReadmissionPreprocessor
│   ├── evaluation/        # Evaluation metrics & curve plotting
│   ├── explainability/    # SHAP & LIME wrapper functions
│   └── models/            # Classical models & TensorFlow ANN training code
├── terraform/             # Infrastructure as Code templates
├── tests/                 # Automated pytest unit & integration test suite
├── docker-compose.yml     # Local multi-container orchestration
├── dvc.yaml               # Data Version Control pipeline specification
├── params.yaml            # Model & preprocessing configuration parameters
└── requirements.txt       # Python package dependencies
```

---

## 3. Code Style & Quality Assurance

PRRP adheres to PEP 8 standards enforced via automated linting and formatting tools.

```bash
# Format code using Black
black src/ api/ dashboard/ tests/

# Run Ruff linter
ruff check .

# Fix auto-fixable lint issues
ruff check --fix .
```

---

## 4. Testing Suite (`pytest`)

The project features a comprehensive testing suite in `tests/` validating preprocessors, models, API routes, and schema serialization.

```bash
# Run all unit and integration tests with verbose output
pytest tests/ -v

# Run tests with code coverage reporting
pytest --cov=src --cov=api tests/
```

### Key Test Specifications
* **`tests/test_preprocessor.py`**: Validates missing value imputation, standard scaling, and one-hot matrix column alignment.
* **`tests/test_api.py`**: Tests `/health`, `/predict`, and `/explain/{patient_id}` HTTP status codes and responses.
* **`tests/test_models.py`**: Verifies probability outputs ($0.0 \le p \le 1.0$) across classical estimators and ANN models.

---

## 5. Continuous Integration (CI) Workflow

Every Pull Request or Push to `main` automatically triggers the GitHub Actions workflow (`.github/workflows/ci.yml`):

```mermaid
flowchart TD
    PR[Developer Opens Pull Request] --> CI[GitHub Actions Runner Triggered]
    CI --> Step1[Set up Python 3.10]
    Step1 --> Step2[Install Dependencies]
    Step2 --> Step3[Lint with Ruff & Black]
    Step3 --> Step4[Run Pytest Suite]
    Step4 --> Step5[Validate DVC Pipeline Dry-Run]
    Step5 --> Merge[PR Approved & Merged]
```
