# ML Pipeline Structure and Devloop
The Patient Readmission Risk Predictor platform contains a reproducible machine learning pipeline with local/CI validation workflows, automated model registration, and real-time/batch serving containers.

## Iterating on ML Code
Developers and data scientists can iterate on the ML codebase and submit pull requests (PRs):

```mermaid
graph TD
    A[Modify Code / params.yaml] --> B[Run Local Tests: pytest]
    B --> C[Run DVC Pipeline: dvc repro]
    C --> D[Push to GitHub / PR]
    D --> E[CI Runner executes tests/ on ubuntu-latest]
```

- **Local Validation**: Run tests locally using `pytest tests/ -v` to check APIs, preprocessors, and metric computations.
- **Continuous Integration (CI)**: Pushing a branch or opening a PR triggers the GitHub Actions workflow defined in `.github/workflows/ci.yml` which builds the environment and validates core pipelines.

## Data Versioning & Pipeline Orchestration (DVC)
Data preprocessing, feature engineering, and training steps are versioned and structured as reproducible stages in [dvc.yaml](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dvc.yaml). Run the pipeline using:

```bash
# Reproduce the entire machine learning pipeline
dvc repro

# Visualize the pipeline stages
dvc dag
```

The pipeline defines three orchestrated stages:
1. **`prepare`**: Loads raw diabetic clinical data, performs cleaning, executes stratified splits, fits the [ReadmissionPreprocessor](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/preprocessor.py), and outputs processed partitions and a serialized `preprocessor.pkl`.
2. **`train_classical`**: Trains Logistic Regression, Random Forest, XGBoost, and the new **Stacking Classifier** (ensembling predictions with a Logistic Regression meta-model). It balances datasets via SMOTE and logs parameters, metrics, and evaluation curves to MLflow.
3. **`train_ann`**: Compiles and trains the TensorFlow Keras Artificial Neural Network with early stopping callbacks, logging metrics and learning rate plateaus.

## Model Training & Champion Lifecycle
The master training script supports tuning hyperparameter configurations via **Optuna** before registering the best run:

```bash
# Hyperparameter optimization (Tuning 10 Optuna trials per model family)
python -m scripts.train_all --tune --trials 10
```

1. **Optuna Tuning**: Evaluates hyperparameter search spaces using 5-fold Stratified Cross-Validation, optimizing for PR-AUC.
2. **Evaluation Plotting**: Generates and logs confusion matrices, ROC curves, and Precision-Recall curves.
3. **Champion Promotion**: Invokes `promote_champion.py` which searches across all MLflow experiments, finds the highest PR-AUC model run, registers it in the Model Registry, and promotes it dynamically by assigning the **`champion`** alias.

## Deploying ML & Serving Architecture
The serving layer is fully containerized and orchestrated via Docker Compose:

```bash
# Build and spin up the complete container network
docker compose up --build
```

- **Robust Fallback Loading**: When the FastAPI server initializes, the lifespan manager checks the remote MLflow registry for the `@champion` model version. If the server is offline or empty, it scans the mapped `./mlruns` directory (bound to `/app/mlruns` in the container) for local runs. If none are found, it dynamically trains a fallback Logistic Regression model to keep the service fully operational.
- **Async Explanations & Redis Caching**: To prevent timeouts during heavy LIME/SHAP computations, FastAPI processes explanations asynchronously in background threads. Results are cached inside a **Redis** container. The frontend polls for explanations, returning LIME iframes and SHAP charts immediately upon completion.
- **HIPAA-Compliant Auditing**: Scoring requests are dynamically tracked by hashing demographic queries and logging transaction metadata in an SQLite audit database.
- **Streamlit Frontend**: A clinician dashboard fetches data from the API and displays predictions, interactive LIME explanation iframes, a **What-If Sandbox** for interactive clinician scenarios, and bulk cohort Plotly visualizations.

## Summary
Here is the whole Patient Readmission Risk Predictor pipeline flow in one diagram:

```mermaid
flowchart TD
    RawData[Raw diabetic_data.csv] --> Prepare[prepare: Preprocess & Split]
    Prepare --> Preprocessor[models/preprocessor.pkl]
    Prepare --> resTrain[data/processed/train_processed.csv]
    
    resTrain --> TrainClas[train_classical: Logistic Regression, RF, XGBoost]
    resTrain --> TrainANN[train_ann: Keras ANN]
    
    TrainClas --> MLflow[(MLflow Tracking & Artifacts)]
    TrainANN --> MLflow
    
    MLflow --> Promote[promote_champion: Registry Promotion]
    Promote --> ProdModel[(Production Champion Model)]
    
    ProdModel --> FastAPI[FastAPI Server]
    Preprocessor --> FastAPI
    
    FastAPI --> Predict[POST /predict]
    FastAPI --> Explain[GET /explain/{patient_id}]
    
    Predict --> Streamlit[Streamlit Clinician Dashboard]
    Explain --> Streamlit
    
    resTrain --> Drift[detect_drift: Evidently AI covariate & target drift check]
    resTrain --> Fairness[analyze_fairness: Subgroup Acc/AUC/SR audits with sample context]
    Drift --> Streamlit
    Fairness --> Streamlit
    
    ruff[GitHub Actions CI: Ruff check & format gates]
```
```

For more details on MLOps architecture, please read [PROJECT_DETAILS.md](PROJECT_DETAILS.md).

[Back to README](README.md)
