# Technical Specification & System Architecture

## 🏥 Patient Readmission Risk Predictor (PRRP)

This document provides a highly detailed breakdown of the end-to-end Machine Learning, MLOps, explainability, API, and frontend components of the **Patient Readmission Risk Predictor (PRRP)** platform.

---

## 1. System Overview & Objective
The primary objective of the PRRP platform is to predict the likelihood of diabetic patients being readmitted to the hospital within 30 days of discharge. 
- **Target Variable (`readmitted`)**: Formulated as a binary classification problem:
  - **Class 1 (Readmitted)**: Patient readmitted within 30 days (`<30` in the raw dataset).
  - **Class 0 (Not Readmitted)**: Patient not readmitted, or readmitted after 30 days (`>30` or `NO` in the raw dataset).
- **Core Strategy**: A comparison between classical ML families (Logistic Regression, Random Forest, XGBoost, SVM, and the Stacking Classifier ensemble) and a Deep Learning Artificial Neural Network (Keras ANN). It uses Optuna for hyperparameter tuning, DVC for pipeline tracking, and MLflow for metric tracking and model registry management.

---

## 2. Technical Stack & Dependencies
All project dependencies are specified in [requirements.txt](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/requirements.txt):

- **Core ML & Deep Learning**:
  - `pandas>=2.2.0` (Data manipulation and transformation)
  - `numpy<2.0.0` (Numerical computation and matrix utilities)
  - `scikit-learn>=1.4.0` (Imputation, scaling, metrics, classical models, cross-validation)
  - `xgboost>=2.0.0` (Gradient-boosted decision trees optimized for class imbalance)
  - `tensorflow>=2.15.0` (Keras ANN framework, callbacks, optimization)
  - `imbalanced-learn>=0.12.0` (SMOTE implementation for training set resampling)
  - `optuna>=3.5.0` (Hyperparameter tuning search space optimization)
- **Explainable AI (XAI)**:
  - `shap>=0.44.0` (Shapley additive explanations for global/local features)
  - `lime>=0.2.0` (Local Interpretable Model-agnostic Explanations for local tabular approximations)
- **MLOps & Storage**:
  - `mlflow>=2.12.0` (Experiment tracking, run metrics, artifact storage, and model registry)
  - `joblib>=1.3.0` (Serialization of the preprocessor pipeline object)
  - `dvc` (Data Version Control pipelines defined in [dvc.yaml](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dvc.yaml))
- **API serving Layer**:
  - `fastapi>=0.111.0` (Asynchronous backend routing engine)
  - `uvicorn>=0.29.0` (ASGI server running FastAPI)
  - `pydantic>=2.7.0` (Inbound data validation and outbound JSON schema definition)
  - `requests>=2.31.0` (HTTP helper for local MLflow tracking server pings)
- **Clinician Dashboard**:
  - `streamlit>=1.34.0` (Clinical frontend application wrapper)
  - `plotly>=5.21.0` (Interactive clinical charting, SHAP visualizations)
  - `matplotlib>=3.8.0` (Backend visualization layout generation)
- **Testing suite**:
  - `pytest>=8.0.0` (Unit tests execution framework)
  - `httpx>=0.27.0` (Asynchronous HTTP requests client for testing endpoints)

---

## 3. Directory Structure & File Map
- [api/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/) - Web serving backend.
  - [main.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/main.py) - Initializes the FastAPI application, mounts middlewares, and registers routers.
  - [model_loader.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/model_loader.py) - Manages the global `ModelState` lifespan, implements model download fallbacks, and serves predictions.
  - [routes/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/) - API endpoint routers:
    - [health.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/health.py) - Diagnostics checks.
    - [predict.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/predict.py) - Multi-stage preprocessor and model predictor.
    - [explain.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/explain.py) - SHAP values and LIME HTML visualization payload.
  - [schemas/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/schemas/) - Pydantic structures:
    - [patient.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/schemas/patient.py) - Full feature contract for single and multi-patient inference inputs.
    - [response.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/schemas/response.py) - Standard schemas for risk assessment predictions and local explanations.
- [dashboard/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/) - Streamlit visualization app.
  - [app.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/app.py) - Frontend application entry point containing the tabs layout.
  - [styles.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/styles.py) - Custom clinical stylesheets, CSS injectors, and layout theme overrides.
  - [components/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/components/) - UI modules:
    - [sidebar.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/components/sidebar.py) - Dynamic demographic inputs sidebar.
    - [risk_card.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/components/risk_card.py) - Premium metric widgets displaying risk tiers and latencies.
    - [shap_chart.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/components/shap_chart.py) - Plotly-based dynamic waterfalls mapping feature impacts.
    - [leaderboard.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/components/leaderboard.py) - Comparison charts pulling metrics from MLflow.
- [data/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/data/) - Datasets repository:
  - `raw/diabetic_data.csv` - Initial dataset of 100,000+ clinical encounters.
  - `processed/` - Prepared training, validation, and test subsets.
- [docker/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/docker/) - Contains `Dockerfile.api` (FastAPI), `Dockerfile.dashboard` (Streamlit), and `Dockerfile.mlflow` (MLflow tracking server).
- [scripts/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/) - Pipeline hooks & automations:
  - [train_all.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/train_all.py) - Orchestrates preprocessing splits, Optuna search spaces, fit parameters, and logging hookups.
  - [promote_champion.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/promote_champion.py) - Registers the best experiment run and promotes it.
  - [detect_drift.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/detect_drift.py) - Computes covariate and prediction drift using Evidently AI.
  - [analyze_fairness.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/analyze_fairness.py) - Evaluates metrics and parity ratios across sliced demographic subgroups.
  - [benchmark_latency.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/benchmark_latency.py) - Measures round-trip client latency and internal server inference ms.
- [terraform/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/terraform/) - Infrastructure as Code:
  - [main.tf](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/terraform/main.tf) - Provisions Artifact Registry, GCS Bucket, Cloud Run containers, and IAM configs on GCP.
- [MODEL_CARD.md](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/MODEL_CARD.md) - Model Intended Use, provenance statistics, limitations, and ethical guidelines.
- [DEPLOYMENT.md](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/DEPLOYMENT.md) - Infrastructure setup manuals for Google Cloud and AWS ECS task launches.
- [src/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/) - Core algorithmic codebase:
  - [data/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/) - Ingestion and processing:
    - [loader.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/loader.py) - Raw CSV data ingestion and mock/synthetic data generators.
    - [preprocessor.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/preprocessor.py) - Implements custom `ReadmissionPreprocessor` scaling and imputation transformer.
    - [splitter.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/splitter.py) - Performs stratified splitting.
  - [models/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/) - Machine learning definitions:
    - [classical.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/classical.py) - Interface for Logistic Regression, SVM, Random Forest, and XGBoost.
    - [ann.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/ann.py) - TensorFlow Keras Sequential ANN builder.
    - [tuner.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/tuner.py) - Optuna study configurations and StratifiedKFold evaluator.
    - [registry.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/registry.py) - MLflow Client transitions.
  - [explainability/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/explainability/) - Model transparency logic:
    - [shap_explainer.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/explainability/shap_explainer.py) - Computes SHAP values dynamically adapting to model types.
    - [lime_explainer.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/explainability/lime_explainer.py) - Fits and renders LIME explanation frames as HTML.
  - [evaluation/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/evaluation/) - Metrics and plots:
    - [metrics.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/evaluation/metrics.py) - Computes F1, precision, recall, ROC-AUC, and PR-AUC, exporting matplotlib plots.
  - [utils/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/utils/) - Configurations:
    - [config.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/utils/config.py) - Reads configuration mappings from `params.yaml` and sets system filepaths.
- [tests/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/tests/) - Unit tests verifying data preparation consistency, metric generation, and API responses.

---

## 4. Data Pipeline & Preprocessing (`ReadmissionPreprocessor`)
Data pipeline flows are managed via [src/data/preprocessor.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/preprocessor.py):

1. **Initial Cleaning**:
   - Replaces all raw string missing indicators (`?`) with standard `NaN` values.
   - Automatically drops columns containing more than **40% missing values** (e.g., `weight`, `payer_code`, and `medical_specialty` if they exceed the threshold).
   - Removes duplicate rows to prevent data leakage.
2. **Target Label Mapping**:
   - Maps raw `readmitted` classifications:
     - `1` if classification equals `<30` (Patient readmitted in under 30 days).
     - `0` if classification equals `>30` or `NO` (Not a high-risk immediate readmission).
3. **Data Splitting**:
   - Splitting is orchestrated stratifiably via [src/data/splitter.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/splitter.py) using a **70% Train / 15% Validation / 15% Test** partition ratio. Stratification preserves class balance (~10% readmission rate) across all subsets.
4. **Imputation & Feature Scaling**:
   - **Numerical Imputation**: Missing numeric values are imputed with feature-wise medians computed during training.
   - **Categorical Imputation**: Nominal features (except age) are imputed with feature-wise modes.
   - **Standardization**: Numerical columns are scaled using `StandardScaler` (Mean = 0, Std = 1).
5. **Special Transformations**:
   - **Age Brackets mapping**: Age intervals (e.g. `[0-10)`, `[10-20)`) are ordinally encoded into integer values ranging from `0` to `9`:
     ```python
     age_mapping = {
         "[0-10)": 0, "[10-20)": 1, "[20-30)": 2, "[30-40)": 3, "[40-50)": 4,
         "[50-60)": 5, "[60-70)": 6, "[70-80)": 7, "[80-90)": 8, "[90-100)": 9
     }
     ```
   - **One-Hot Encoding**: Non-ordinal categorical features (like `race`, `gender`, medications like `insulin`, `A1Cresult`, etc.) are one-hot encoded (`drop_first=True` to avoid multi-collinearity).
   - **Test & Inference Alignment**: Features are aligned dynamically to the schema defined during training. Unseen features or missing categories at inference time are automatically filled with `0` values to guarantee robustness.
6. **Class Balancing (SMOTE)**:
   - Resampling is applied **only to the training set** to prevent data leakage. Synthetic Minority Over-sampling Technique (SMOTE) generates synthetic samples of Class 1 (Readmitted) encounters until both target categories are balanced 50/50.

---

## 5. Machine Learning Models
Model properties are defined in [src/models/classical.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/classical.py) and [src/models/ann.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/ann.py):

### 5.1 Classical ML Models
- **Logistic Regression**:
  - Penalty: `l2` regularization.
  - Solver: `lbfgs`.
  - Max Iterations: `1000`.
- **Random Forest Classifier**:
  - Out-of-bag metrics evaluation enabled.
  - Runs in parallel leveraging all host CPU cores (`n_jobs: -1`).
- **XGBoost Classifier**:
  - Evaluation metric: PR-AUC (`aucpr`).
  - Class imbalance handling: `scale_pos_weight` is set to `9.0` (calculated from the imbalance ratio of negative-to-positive classes in the training partition).
- **Support Vector Machine (SVM)**:
  - Standard Support Vector Classifier (`SVC`) configured with kernel evaluation probability outputs enabled.
- **Stacking Classifier**:
  - Combined ensemble model stacking predictions of XGBoost, Random Forest, and Logistic Regression base estimators.
  - Employs a Logistic Regression meta-model to produce optimized combined probabilities.

### 5.2 Deep Learning Model (Keras ANN)
A Multilayer Perceptron built using TensorFlow/Keras:
- **Input Layer**: Fits dynamically depending on preprocessor one-hot feature output size.
- **Dense Layer 1**: `256` units with `ReLU` activation.
- **Normalizing Layer**: `BatchNormalization` applied directly to first-layer outputs.
- **Dropout Layer 1**: `30%` neurons dropped randomly to mitigate overfitting.
- **Dense Layer 2**: `128` units with `ReLU` activation.
- **Dropout Layer 2**: `20%` neurons dropped.
- **Output Layer**: `1` unit outputting sigmoid probabilities (values representing risk scores between 0 and 1).
- **Optimization Strategy**: Compiled using `Adam` optimizer (base learning rate of `0.001`), minimizing `binary_crossentropy`. It logs Accuracy, Precision-Recall AUC (PR-AUC), and ROC-AUC.

---

## 6. Hyperparameter Tuning (Optuna)
Optuna is configured in [src/models/tuner.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/tuner.py):
- **Objective Function**: Optimizes for **PR-AUC** (Average Precision) using **5-Fold Stratified Cross-Validation** to select generalization parameters.
- **Search Spaces**:
  - *Logistic Regression*: Regularization strength `C` searched log-uniformly between `0.001` and `100.0`.
  - *SVM*: Penalty strength `C` searched log-uniformly between `0.01` and `10.0`, with kernel choice dynamically selected between `["linear", "rbf"]`.
  - *Random Forest*: Number of estimators: `100` to `500`; max depth: `3` to `20`; minimum samples split: `2` to `10`.
  - *XGBoost*: Estimators: `100` to `500`; max depth: `3` to `10`; learning rate: `0.01` to `0.30`; subsample ratio: `0.6` to `1.0`; colsample by tree ratio: `0.6` to `1.0`.

---

## 7. MLOps, DVC, & MLflow Tracking
Orchestrated pipeline executions are mapped under [dvc.yaml](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dvc.yaml):

```yaml
stages:
  prepare:
    cmd: python -m src.data.preprocessor
    deps:
      - data/raw/diabetic_data.csv
      - src/data/preprocessor.py
    outs:
      - data/processed/
      - models/preprocessor.pkl
  
  train_classical:
    cmd: python -m scripts.train_all --model-type classical
    deps:
      - data/processed/
      - src/models/classical.py
    outs:
      - mlruns/
  
  train_ann:
    cmd: python -m scripts.train_all --model-type ann
    deps:
      - data/processed/
      - src/models/ann.py
```

### 7.1 MLflow Logging Flow
- Runs are grouped under two MLflow Experiments: `classical_ml` (Scikit-Learn estimators/XGBoost) and `deep_learning` (TensorFlow Keras model).
- The training scripts log parameters (hyperparameters, architectures), run metadata, validation/test evaluation metrics, and performance charts (Confusion Matrix, ROC Curve, and PR-Curve png files).
- Saved binary objects (`preprocessor.pkl` and estimators) are uploaded as serialized MLflow model artifacts.

### 7.2 Champion Model Registry & Promotion
Handled by [src/models/registry.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/registry.py):
1. Programmatically searches all MLflow experiments and scans every log history.
2. Identifies the run with the absolute highest `pr_auc` metric.
3. Automatically registers that model in the MLflow Model Registry under the name `readmission_champion`.
4. Promotes the newly registered version to the **Production** stage and programmatically sets the registry alias to **`champion`**.

---

## 8. Inference Server (FastAPI API Layer)
The serving engine is built in [api/main.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/main.py):

### 8.1 Lifespan & `ModelState` Loader Fallback Strategy
At server startup, the lifespan hooks instantiate a global `ModelState` container which initializes the preprocessor and loading strategies. If the MLflow server is offline, empty, or unprovisioned, the model loader falls back gracefully in stages:
1. **MLflow Production Model Registry**: Connects to `http://mlflow:5000` to fetch the model version assigned the `"champion"` alias for registry model `readmission_champion`.
2. **Local Runs Directory Scans**: Connects to the local filesystem-based `/app/mlruns` directory (mounted from host `./mlruns`). Scans all experiments, sorts metrics based on `pr_auc DESC`, and loads the best found local serialized run.
3. **Automated Fallback Training**: If `./mlruns` is empty or missing, the server programmatically generates a synthetic clinical dataset, fits a baseline `ReadmissionPreprocessor`, trains a baseline `LogisticRegression` classifier, saves the configuration artifacts locally, and sets it as the active model. **This ensures the API remains fully functional and robust even in a completely fresh sandbox.**

### 8.2 Endpoints Spec
- **`GET /health`**
  - Returns connection/status diagnostics for the model loader, indicating if preprocessors, background databases, and classifiers are actively loaded in memory.
- **`GET /models`**
  - Fetches the active registry of all trained runs tracked on MLflow (sorted by PR-AUC) to output comparative metrics to the API.
- **`POST /predict`**
  - Payload validated via a Pydantic `PatientInput` schema.
  - Missing features are filled with medians/modes.
  - Renders risk probabilities and categorizes patient into tiers (Low, Medium, High).
  - Caches input data preprocessed features in Redis or in-memory map.
  - Dispatches LIME and SHAP explainability calculations asynchronously via FastAPI `BackgroundTasks`.
  - Logs audit transaction records (hashed demographic query features) to an SQLite compliance DB (`/app/data/audit_logs.db`).
- **`GET /explain/{patient_id}`**
  - Checks calculation progress. Returns a `202 Accepted` status if explanation tasks are pending.
  - Returns a `200 OK` status with the cached SHAP feature-weight maps and LIME interactive tabular layout once computation completes.

---

## 9. Explainability Engine (SHAP & LIME)
Model explainability calculations are isolated in [src/explainability/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/explainability/):

### 9.1 SHAP Explainer Selector
Implements dynamic mapping depending on loaded estimator structures:
- **XGBoost & Random Forest**: Uses `shap.TreeExplainer`.
- **Logistic Regression**: Uses `shap.LinearExplainer` using a summarized subset of the training set computed via K-Means clustering (50 cluster centroids) as background distribution reference.
- **TensorFlow Keras ANN**: Uses `shap.DeepExplainer` mapping inputs as `float32` tensors.
- **Generic Fallback**: Falls back to `shap.KernelExplainer` routing outputs via `predict_proba`.
- The outputs return individual feature contributions relative to the baseline expectation score (`base_value`).

### 9.2 LIME Tabular Explainer
- Instantiates a `LimeTabularExplainer` fitted against the preprocessing outputs (`X_train.values`) using features labels, configured for classification mode.
- TensorFlow inputs are mapped via a custom wrapper array formatting outputs to fit standard `predict_proba` matrix formats (e.g., `np.hstack([1.0 - preds, preds])`).
- Generates localized feature weight mappings and exports an interactive HTML frame representation (`exp.as_html()`) directly to the Streamlit UI.

---

## 10. Clinician Dashboard (Streamlit Frontend)
The clinical frontend is wrapped under [dashboard/app.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/app.py):

- **Visual Theme & CSS Injection (`styles.py`)**:
  - Implements a clinical theme using custom CSS injection (e.g., font family mappings, rounded layout widgets, styled clinical container bounds, soft color tiers).
- **Tab 1: Score Patient**:
  - Generates a control panel for key indicators (Age, time in hospital, procedures count, medication counts, diagnoses count, A1C result, insulin status, diabetes medication status).
  - Integrates an interactive **What-If Risk Sandbox** allowing users to dynamically tweak clinical variables and instantly re-run predictions.
  - Displays risk indicators utilizing colored metrics cards:
    - Low Risk: Blue / Green tones.
    - Medium Risk: Amber / Orange warning tones.
    - High Risk: Red warning tones.
  - Dynamically displays Plotly waterfall charts representing the top positive/negative SHAP feature drivers.
  - Renders the interactive LIME visual HTML container within an iframe.
- **Tab 2: Bulk CSV Upload**:
  - Accepts CSV file uploads containing patient profiles, validates alignment with the feature columns schema, handles missing values, and triggers batch API predictions.
  - Displays bulk cohort metrics (risk distributions, counts of high-risk patients) using interactive Plotly pie charts and histograms.
  - Appends `Risk Score` and `Risk Tier` to scored patient sheets for download.
- **Tab 3: Model Comparison**:
  - Queries the FastAPI endpoint to fetch a list of all logged runs.
  - Renders a comparison table (PR-AUC, ROC-AUC, F1, Accuracy) and flags the champion model.

---

## 11. Testing & Verification Suite
Tests are defined in the [tests/](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/tests/) folder:

- **`test_preprocessor.py`**:
  - Verifies raw dataset handling, missing value mapping, ordinal scaling mappings, categorical encoding, and shape outputs on dummy records.
- **`test_metrics.py`**:
  - Verifies computation outputs of precision, recall, accuracy, F1, ROC-AUC, and PR-AUC, and checks the shapes and paths of exported Matplotlib charts.
- **`test_api.py`**:
  - Leverages HTTPX to test the FastAPI app. Validates `/health` check states, tests prediction status returns on valid/invalid inputs, validates explanation endpoint responses, and **verifies the in-memory fallback caching path** (`model_state.use_redis = False`) when the Redis cache container is offline.

---

## 12. Post-Deployment Monitoring, Fairness & Infrastructure (IaC)

### 12.1 Data & Prediction Drift (Evidently AI)
Managed via [scripts/detect_drift.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/detect_drift.py):
* Compares incoming patient features (`data/processed/test_processed.csv`) against training reference data (`data/processed/train_processed.csv`).
* Evaluates covariate feature shift via `DataDriftPreset` and target prediction shift via `TargetDriftPreset`.
* Renders an interactive report frame at `dashboard/drift_report.html` embedded directly inside the Streamlit dashboard tab.

### 12.2 Demographic Fairness Audits
Managed via [scripts/analyze_fairness.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/analyze_fairness.py):
* Slices validation outputs by **Race** (`race_*` dummy categories mapped via scaled numeric flag filters) and **Gender** (`gender_Male`).
* Calculates subgroup **Accuracy**, **ROC-AUC**, and **Selection Rate** (target positive prediction percentage).
* Computes and logs the **subgroup sample size ($n$)** for each category to ensure small-sample variance isn't misread as model bias.
* Evaluates demographic parity ratios relative to the Caucasian majority reference.

### 12.3 API Latency Benchmarking
Orchestrated via [scripts/benchmark_latency.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/benchmark_latency.py):
* Fires 20 concurrent requests across 3 concurrent worker threads to evaluate round-trip P50, P90, and P95 latencies.
* Separately logs **Client Round-Trip Latency** (includes network and thread queue delays) and **API Internal Inference Latency** (model prediction + preprocessor execution only).
* Documents GIL (Global Interpreter Lock) contention delays caused by CPU-bound background explanation tasks, recommending multi-process configurations (`--workers 4`) for production.

### 12.4 Infrastructure as Code (IaC) & Cloud Deployments
Provisioned via [terraform/main.tf](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/terraform/main.tf) and documented in [DEPLOYMENT.md](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/DEPLOYMENT.md):
* **Terraform Configurations**: Automated setup for Google Cloud Artifact Registry repository, Cloud Run API serving containers, Cloud Run Streamlit frontend dashboard, and Google Cloud Storage (GCS) buckets for remote MLflow artifact tracking.
* **AWS Fargate Guide**: Step-by-step pipeline mappings to pull/push containers from Amazon ECR, store weights in S3 buckets, and configure ElastiCache Redis nodes.
* **Model Card Guidelines**: Integrated [MODEL_CARD.md](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/MODEL_CARD.md) defining clinician intended scope and limitations for clinical audits.
* **CI/CD format checks**: Modified [.github/workflows/ci.yml](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/.github/workflows/ci.yml) to run automatic formatting checks and lint gates using `ruff check` and `ruff format --check`.
