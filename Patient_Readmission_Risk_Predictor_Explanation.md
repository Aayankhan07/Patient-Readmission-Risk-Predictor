# Patient Readmission Risk Predictor: Technical Walkthrough & Architecture Reference

## 1. Project Directory Structure

```
.
├── api/                       # API serving layer
│   ├── main.py                # FastAPI server entry point and lifecycle manager
│   ├── model_loader.py        # ModelState state container & model fallbacks
│   ├── routes/                # Endpoint route definitions
│   │   ├── explain.py         # SHAP and LIME diagnostics calculator
│   │   ├── health.py          # Server health metrics and MLflow run lists
│   │   └── predict.py         # Real-time inference route
│   └── schemas/               # Pydantic validation structures
│       ├── patient.py         # Demographic and clinical inputs contract
│       └── response.py        # Outbound JSON structure validations
├── dashboard/                 # Streamlit clinical dashboard frontend
│   ├── app.py                 # Multi-tab view router and UI elements
│   ├── styles.py              # CSS styling rules and clinical layout injectors
│   └── components/            # UI components
│       ├── leaderboard.py     # Comparison charts and model audit table
│       ├── risk_card.py       # Metrics widgets showing patient scores and latencies
│       ├── shap_chart.py      # Plotly waterfall feature contribution charts
│       └── sidebar.py         # Navigation options and API status checkers
├── data/                      # Dataset folders
│   ├── raw/                   # Raw clinical encounters database (diabetic_data.csv)
│   └── processed/             # Balanced and split CSV partitions
├── docker/                    # Container configurations
│   ├── Dockerfile.api         # FastAPI container config
│   ├── Dockerfile.dashboard   # Streamlit container config
│   └── Dockerfile.mlflow      # MLflow tracking server container config
├── models/                    # Serialized local assets (preprocessor.pkl)
├── scripts/                   # Automations and pipeline orchestrations
│   ├── promote_champion.py    # Search and promote the best run to Production
│   ├── train_all.py           # Training loop orchestration script
│   ├── detect_drift.py        # Post-deployment data/prediction drift checks (Evidently AI)
│   ├── analyze_fairness.py    # Demographic metrics & demographic parity analysis
│   └── benchmark_latency.py   # Latency P50/P90/P95 concurrency benchmarking tool
├── terraform/                 # Infrastructure as Code (IaC) configuration
│   └── main.tf                # Provisions Cloud Run API, Dashboard, GCS buckets on GCP
├── DEPLOYMENT.md              # Cloud deployment reference guide (AWS and GCP)
├── MODEL_CARD.md              # Healthcare domain model card, metrics, and limitations
├── src/                       # Algorithmic code
│   ├── data/                  # Preprocessing routines
│   │   ├── loader.py          # Data ingestion and synthetic generation logic
│   │   ├── preprocessor.py    # ReadmissionPreprocessor fit/transform class
│   │   └── splitter.py        # Stratified dataset split routines
│   ├── evaluation/            # Custom metrics and plot builders
│   │   └── metrics.py         # PR-AUC, ROC-AUC calculators & confusion matrix outputs
│   ├── explainability/        # Model transparency layers
│   │   ├── lime_explainer.py  # Local tabular LIME explainer wrapper
│   │   └── shap_explainer.py  # Model-type aware SHAP explainer wrapper
│   ├── models/                # ML architectures
│   │   ├── ann.py             # Keras Artificial Neural Network builder
│   │   ├── classical.py       # scikit-learn & XGBoost model suppliers
│   │   ├── registry.py        # MLflow programmatical staging transitions
│   │   └── tuner.py           # Optuna tuning loops with StratifiedKFold
│   └── utils/                 # Utilities
│       └── config.py          # Paths and parameter loader
├── tests/                     # Test suites
│   ├── test_api.py            # API routing, fallback schemas, and Redis tests
│   ├── test_metrics.py        # Metric output value verifiers
│   └── test_preprocessor.py   # Transformer fit/transform data checkers
├── docker-compose.yml         # Container orchestration manifest (API, Redis, MLflow, Dashboard)
├── dvc.yaml                   # Data Version Control stage pipeline
├── params.yaml                # Hyperparameters, paths, and training configs
└── requirements.txt           # Environment dependencies manifest (evidently, ruff pinned)
```

---

## 2. Architectural Overview

The **Patient Readmission Risk Predictor (PRRP)** is designed around a decoupled, three-tier architecture orchestrated via Docker Compose:

1. **Presentation Layer (Streamlit)**: Designed for clinicians. It provides interactive widgets to score patients, accepts bulk CSV uploads, and interfaces with the FastAPI layer to fetch predictions, feature-attribution waterfalls (SHAP), and boundary-approximation diagrams (LIME).
2. **Serving Layer (FastAPI)**: Serves predictions statelessly. Features are scaled and imputed via a serialized pipeline object (`preprocessor.pkl`), and predictions are routed through a thread-safe singleton state class (`ModelState`). In-memory caching maps prediction UUIDs to inputs to support downstream explanations.
3. **Data & ML Lifecycle Layer (DVC + MLflow + Optuna)**: Orchestrates data ingestion, splits, SMOTE sampling, hyperparameter search, and model logging. Runs are tracked in MLflow. An automated script evaluates run logs, registers the model with the highest Precision-Recall AUC (PR-AUC), and promotes it to `"Production"`.

---

## 3. Detailed File-by-File Walkthrough

---

### [api/main.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/main.py)

#### 1. Purpose
Sets up the FastAPI application, mounts CORS configurations, manages the server lifecycle, and registers endpoint sub-routers.

#### 2. Top-to-Bottom Code Walkthrough
- **Line 2: `os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"`**
  - **What**: Sets an environment variable allowing MLflow to use local filesystem storage for metadata tracking if a remote database is unavailable.
  - **Why**: By default, MLflow warns or blocks file-based URI operations under specific system conditions. Explicitly enabling this ensures local runs can be loaded from `./mlruns` if the primary registry is offline.
- **Lines 10-17: `@asynccontextmanager async def lifespan(app: FastAPI)`**
  - **What**: Implements FastAPI’s lifespan protocol. Calls `model_state.load()` on server startup and clears the predictions cache (`predictions_store.clear()`) on teardown.
  - **Why**: Legacy startup/shutdown events (`@app.on_event`) are deprecated. The lifespan context manager handles initialization tasks asynchronously before the server accepts traffic, and performs teardown operations during shutdown.
- **Lines 25-32: `CORSMiddleware`**
  - **What**: Configures Cross-Origin Resource Sharing (CORS) with wildcard permissions (`allow_origins=["*"]`).
  - **Why**: Allows the Streamlit dashboard (running on a different port, e.g. `8501`) to perform API requests to FastAPI (running on `8000`).
  - **Tradeoff**: Wildcard rules (`*`) are ideal for sandboxed or local development but pose cross-site script execution risks in production. Production deployments should restrict origins to specific, verified domain aliases.
- **Lines 35-37: `app.include_router(...)`**
  - **What**: Mounts endpoint sub-routers (`health`, `predict`, `explain`) under the application namespaces.
  - **Why**: Implements the Router Pattern to keep the codebase modular, clean, and extensible.

#### 3. Connections
- **Calls**: `model_state.load()` inside [api/model_loader.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20### [api/model_loader.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/model_loader.py)

#### 1. Purpose
Implements a stateful singleton (`ModelState`) that handles preprocessing, background dataset loading, Redis cache client initialization, prediction serialization caching, and registry model loading (retrieving the `@champion` model alias).

#### 2. Top-to-Bottom Code Walkthrough
- **Class `ModelState`**
  - **Purpose**: A thread-safe container holding model weights, preprocessor state, background distributions, and Redis client caches.
- **`load(self)`**
  - **Step 1: Load Preprocessor** (Lines 28-43): Loads the fitted Standard Scaler/categorical preprocessor. If missing, it generates a baseline preprocessor using synthetic features.
  - **Step 2: Setup Background Dataset** (Lines 45-58): Reads the training data reference distribution.
  - **Step 3: Redis Client Setup**: Establishes connection to the Redis container (`redis:6379`). Sets `self.use_redis = True` on success.
  - **Step 4: Load Model from MLflow** (Lines 60-97): Connects to the tracking server at `http://mlflow:5000`. Queries `readmission_champion` and attempts to load the version assigned the **`champion`** alias.
  - **Fallback 1: Search Local Runs**: If the registry lacks the alias or is unreachable, it scans the `/app/mlruns` directory (mounted from host `./mlruns`) to load the run with the highest PR-AUC.
  - **Fallback 2: Build Baseline Classifier**: If no runs are found locally, it dynamically fits a Logistic Regression model to ensure API health.
- **`store_prediction(self, patient_id, df_preprocessed)` & `retrieve_prediction(self, patient_id)`**
  - Serializes and stores patient dataframes in Redis (or in-memory fallback) using JSON string splits (`orient="split"`) to ensure data preservation across async routes.

#### 3. Connections
- **Calls**: [src/data/preprocessor.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/preprocessor.py) (transformations) and Redis cache server.
- **Called by**: FastAPI lifespan events and API routes.

#### 4. Design Patterns & Architectural Choices
- **Singleton Pattern**: Injects a single memory state across asynchronous router threads.
- **Fallback Chain Pattern**: Ensures model availability through multiple redundancy layers.
- **Caching Pattern**: Leverages Redis for stateless, distributed serialization storage of tabular dataframes.

> [!NOTE]
> - **Pydantic V2 Migration**: Migrated the `PatientInput` Config class to Pydantic V2 `model_config = ConfigDict(populate_by_name=True)` to resolve deprecation warnings.
> - **MLflow Alias Tagging**: Migrated model staging from deprecated client stages (`stages=["Production"]`) to MLflow 2.x alias queries (`get_model_version_by_alias(..., "champion")`).`class Config:` instead of Pydantic V2's `model_config` generates deprecation warnings.
> - **MLflow Registry Warnings**: `client.get_latest_versions(..., stages=["Production"])` is deprecated since MLflow 2.9.0. Future versions should use tags to reference the Production champion.
> - **Inference Warning**: Passing DataFrames to a Logistic Regression model fitted on numpy arrays triggers standard scikit-learn feature name warnings.

---

### [api/routes/predict.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/predict.py)

#### 1. Purpose
Exposes the post-prediction endpoint to preprocess patient details, execute model inference, categorize risk tiers, hash clinical queries, log transactions to the SQLite audit database, cache variables, and dispatch background explainability tasks.

#### 2. Top-to-Bottom Code Walkthrough
- **`get_risk_tier(score: float)`** (Lines 11-17)
  - Maps numerical risk score to Low (`< 0.35`), Medium (`0.35 - 0.65`), or High (`> 0.65`) classification bounds.
- **`predict_readmission(patient: PatientInput, background_tasks: BackgroundTasks)`**
  - **Step 1**: Preprocesses patient inputs into standard features arrays using `model_state.preprocessor.transform`.
  - **Step 2**: Scores the patient's probability via the active champion model.
  - **Step 3**: Serializes and caches the preprocessed dataframe in Redis under key `pred:{patient_id}`.
  - **Step 4**: Initializes prediction status as `"pending"` in Redis.
  - **Step 5**: Dispatches `compute_explanation_background` as a background task. This performs LIME and SHAP computations in a non-blocking FastAPI worker thread.
  - **Step 6**: Calls `log_prediction_audit` from [api/utils/audit.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/utils/audit.py) to hash demographic features and log query metadata (patient ID, risk tier, latency, model version) into an SQLite audit DB (`/app/data/audit_logs.db`) for HIPAA compliance.
  - **Step 7**: Returns a `PredictionResponse` immediately containing patient ID, risk score, tier, and latency.

#### 3. Connections
- **Calls**: preprocessor transforms, Redis client caching, and SQLite audit utilities.
- **Called by**: Clinician UI (Streamlit single scoring or bulk uploads).

#### 4. Design Patterns & Architectural Choices
- **Worker Thread Pool (Async Queuing)**: Defers resource-heavy explainability tasks (SHAP/LIME) to a background queue, keeping prediction response latency in milliseconds.
- **Audit Logger Pattern**: Implements hashing and persistent local logging of patient assessments to satisfy HIPAA compliance guidelines.

---

### [api/routes/explain.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/explain.py)

#### 1. Purpose
Exposes the explainability query endpoint, retrieving background-calculated LIME and SHAP payloads from the Redis cache.

#### 2. Top-to-Bottom Code Walkthrough
- **`explain_prediction(patient_id: str)`** (Lines 8-44)
  - **Step 1**: Queries the Redis cache (or local memory) for `status:{patient_id}`.
  - **Step 2**: If the status is `"pending"`, returns a `202 Accepted` JSON response immediately. This indicates the task has been received but is still calculating.
  - **Step 3**: If the status starts with `"failed"`, raises an HTTP 500 error outlining the background exception details.
  - **Step 4**: If the status is completed, fetches the stored JSON string `explain:{patient_id}` from Redis, parses it, and serves the LIME HTML + SHAP dictionary with a `200 OK` status.

#### 3. Connections
- **Calls**: Redis client caching wrappers.
- **Called by**: Streamlit clinician dashboard tab widgets.

#### 4. Design Patterns & Architectural Choices
- **Polling Pattern**: Allows the Streamlit client to periodically query prediction status in a non-blocking manner.
- **Distributed Cache Integration**: Ensures that heavy explanation calculations can be retrieved by frontend clients statelessly without re-computing SHAP/LIME inputs.

---

### [api/routes/health.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/health.py)

#### 1. Purpose
Exposes diagnostics endpoints to monitor server health and retrieve logged model metrics from MLflow.

#### 2. Top-to-Bottom Code Walkthrough
- **`health_check()`** (Lines 8-21)
  - **What**: Returns a status JSON indicating if both the model and preprocessor are loaded.
  - **Why**: Used by container orchestration tools (e.g. Docker Compose) and health monitors to verify the service is ready.
- **`get_models()`** (Lines 23-76)
  - **What**: Connects to MLflow, searches all experiments, extracts logged runs, and returns their metrics.
  - **Why**: Populates the Model Comparison tab in the Streamlit dashboard, letting clinicians compare the performance of different model architectures.
  - **Fallback**: If the MLflow server is unreachable, it logs a warning and returns the details of the active model with hardcoded performance metrics (e.g. PR-AUC = 0.742) to keep the UI populated.

#### 3. Connections
- **Calls**: `MlflowClient` APIs.
- **Called by**: Streamlit frontend components.

---

### [api/schemas/patient.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/schemas/patient.py)

#### 1. Purpose
Defines the Pydantic schema for patient input validation, setting default values for secondary features based on training set medians/modes.

#### 2. Top-to-Bottom Code Walkthrough
- **Class `PatientInput`**
  - **What**: Defines input fields and types:
    - Primary features (e.g. `age`, `time_in_hospital`, `num_medications`, `insulin`) require explicit client values.
    - Secondary features (e.g. nominal medications, demographics) use default values derived from training set medians and modes.
  - **Pydantic Fields**: Uses `Field(..., alias="name")` to map hyphenated CSV column headers (like `glyburide-metformin`) to valid Python variable names (like `glyburide_metformin`).
  - **`Config` Class**: Enables `populate_by_name = True` to allow parsing input data by either its Pydantic attribute name or its alias.

#### 3. Connections
- **Called by**: [api/routes/predict.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/predict.py) to validate inbound requests.

---

### [api/schemas/response.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/schemas/response.py)

#### 1. Purpose
Defines Pydantic response models, enforcing structured validation for outgoing API responses.

#### 2. Top-to-Bottom Code Walkthrough
- **`PredictionResponse`**: Enforces the return schema for predictions (contains `patient_id`, `risk_score`, `risk_tier`, `model_version`, and `inference_ms`).
- **`ExplainResponse`**: Enforces the return schema for explanations (contains `patient_id`, `shap_values` dictionary, `top_risk_factors` list, `base_value`, and `lime_html` string).
- **`ModelInfo` & `ModelsResponse`**: Enforces the schema for MLflow run metrics returned by the `/models` endpoint.

#### 3. Connections
- **Called by**: [api/routes/predict.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/predict.py), [api/routes/explain.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/explain.py), and [api/routes/health.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/api/routes/health.py).

---

### [src/data/loader.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/loader.py)

#### 1. Purpose
Handles raw data ingestion and implements a synthetic data generator to simulate the Kaggle diabetic dataset schema.

#### 2. Top-to-Bottom Code Walkthrough
- **`generate_synthetic_data(path, num_samples)`** (Lines 6-68)
  - **What**: Generates a synthetic DataFrame matching the feature distribution, types, and labels of the raw dataset.
  - **Why**: Ensures the training and validation pipelines can run out-of-the-box in development environments without manually downloading raw dataset files.
  - **How**: Uses `np.random.choice` with predefined probability arrays (e.g. `p=[0.75, 0.18, 0.02, 0.02, 0.01, 0.02]` for races) to mimic the real dataset's distribution.
- **`load_raw_data()`** (Lines 70-77)
  - **What**: Ingests raw data from `RAW_DATA_PATH`.
  - **Fallback**: If the raw data is missing, it calls `generate_synthetic_data` to bootstrap the workspace.

#### 3. Connections
- **Calls**: Path helpers in [src/utils/config.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/utils/config.py).
- **Called by**: Preprocessing routines and training scripts.

---

### [src/data/splitter.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/splitter.py)

#### 1. Purpose
Splits the dataset into stratified training, validation, and test subsets to preserve class balance.

#### 2. Top-to-Bottom Code Walkthrough
- **`split_data(df, target_col)`** (Lines 5-39)
  - **Step 1**: Splits the dataset into a train/validation pool (85%) and a test set (15%) using `train_test_split` with `stratify=df[target_col]`.
  - **Step 2**: Calculates the relative validation split ratio for the remaining data pool:
    $$\text{relative\_val\_size} = \frac{\text{val\_size}}{1.0 - \text{test\_size}} = \frac{0.15}{0.85} \approx 17.65\%$$
  - **Step 3**: Splits the train/validation pool into separate training (70% total) and validation (15% total) sets using the calculated ratio.
  - **Why Stratify**: The dataset is highly imbalanced (~10% readmitted). Using standard random splitting could lead to class distribution drift, resulting in unstable model evaluation. Stratification guarantees each subset retains the original target class balance.

#### 3. Connections
- **Called by**: Preprocessing pipelines and training orchestrators.

---

### [src/data/preprocessor.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/data/preprocessor.py)

#### 1. Purpose
Implements a custom scikit-learn transformer class (`ReadmissionPreprocessor`) to handle imputation, scaling, and categorical encoding.

#### 2. Top-to-Bottom Code Walkthrough
- **Class `ReadmissionPreprocessor(BaseEstimator, TransformerMixin)`**
  - **Why**: Inherits from scikit-learn's helper classes to integrate seamlessly into Scikit-Learn pipelines.
- **`fit(self, X, y)`** (Lines 27-59)
  - **Step 1**: Replaces `?` indicators with `NaN`.
  - **Step 2**: Scans data types to separate numerical columns from categorical columns, excluding structural keys like `encounter_id`.
  - **Step 3**: Computes and stores median values for numerical columns and mode values for categorical columns to use for downstream imputation.
  - **Step 4**: Applies preprocessing transformations (except final scaling) to the input to determine the final feature layout (`self.feature_columns_`).
  - **Step 5**: Fits the `StandardScaler` on the preprocessed feature matrix.
- **`_preprocess_except_scaling(self, X)`** (Lines 61-99)
  - **What**: Implements the preprocessing steps:
    - Imputes numerical features with the fitted medians.
    - Imputes categorical features with the fitted modes.
    - Maps age brackets to ordinal integers:
      ```python
      X['age'] = X['age'].map(lambda x: self.age_mapping.get(str(x), 5))
      ```
    - Calls `pd.get_dummies` to one-hot encode nominal categories.
    - Reindexes columns to match `self.feature_columns_`, filling missing columns with `0`. This handles unseen or missing categories at inference time.
    - Drops primary/foreign keys (`encounter_id`, `patient_nbr`).
- **`transform(self, X)`** (Lines 101-104)
  - **What**: Applies the transformations and scales the numeric outputs using the fitted `StandardScaler`.
- **`preprocess_raw_dataset(df)`** (Lines 106-126)
  - **What**: Preprocesses the raw dataset:
    - Drops columns where more than 40% of the rows are missing.
    - Drops duplicate rows.
    - Maps the target variable `readmitted` to a binary label (1 if `<30`, 0 otherwise).
- **`apply_smote(X, y)`** (Lines 128-133)
  - **What**: Balances target classes using the Synthetic Minority Over-sampling Technique (SMOTE).
  - **Why**: SMOTE generates synthetic minority class examples by interpolating between neighboring minority samples. This helps models learn classification boundaries for the minority class without the overfitting associated with simple oversampling.

#### 3. Connections
- **Called by**: The DVC pipeline (`prepare` stage) and the FastAPI server (during model loading and inference).

> [!NOTE]
> - **Pandas Downcasting Warning**: `replace('?', np.nan)` triggers a pandas downcasting warning. Future versions should use explicit casting to avoid this.

---

### [src/models/classical.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/classical.py)

#### 1. Purpose
Initializes and returns classical machine learning classifiers (Logistic Regression, SVM, Random Forest, XGBoost) using parameters from `params.yaml`.

#### 2. Top-to-Bottom Code Walkthrough
- **`get_logistic_regression(params)`** (Lines 7-18): Instantiates a `LogisticRegression` model with L2 regularization and the `lbfgs` solver.
- **`get_svm(params)`** (Lines 20-30): Instantiates a Support Vector Classifier (`SVC`) with `probability=True` to enable probability estimation.
  - **Tradeoff**: Setting `probability=True` requires Platt scaling, which internally runs 5-fold cross-validation. This significantly increases training time.
- **`get_random_forest(params)`** (Lines 32-41): Instantiates a `RandomForestClassifier` running on all available cores (`n_jobs: -1`).
- **`get_xgboost(params, scale_pos_weight)`** (Lines 43-57): Instantiates an `XGBClassifier` using the PR-AUC evaluation metric.
  - **Why `scale_pos_weight`**: Adjusts the loss function to penalize misclassifications of the minority class. It is set to the ratio of negative-to-positive samples to handle class imbalance.

#### 3. Connections
- **Called by**: Training scripts and Optuna tuning modules.

---

### [src/models/ann.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/ann.py)

#### 1. Purpose
Builds and compiles the Keras Artificial Neural Network (ANN) model architecture.

#### 2. Top-to-Bottom Code Walkthrough
- **`build_ann_model(input_dim, learning_rate)`** (Lines 7-31)
  - **Architecture**:
    - `Input(shape=(input_dim,))`: Dynamically configures the input layer dimension based on the preprocessed feature count.
    - `Dense(256, activation="relu")`: First hidden layer with 256 neurons.
    - `BatchNormalization()`: Normalizes layer inputs to reduce internal covariate shift and stabilize training.
    - `Dropout(0.3)`: Randomly drops 30% of neurons to prevent overfitting.
    - `Dense(128, activation="relu")`: Second hidden layer with 128 neurons.
    - `Dropout(0.2)`: Drops 20% of neurons.
    - `Dense(1, activation="sigmoid")`: Output layer returning a probability score between 0 and 1.
  - **Compilation**: Compiled with the `Adam` optimizer, `binary_crossentropy` loss, and metrics to track Accuracy, PR-AUC, and ROC-AUC.

#### 3. Connections
- **Called by**: The deep learning training pipeline.

---

### [src/models/tuner.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/tuner.py)

#### 1. Purpose
Tunes hyperparameters for classical models using Optuna.

#### 2. Top-to-Bottom Code Walkthrough
- **`tune_model(model_name, X, y, n_trials, timeout)`** (Lines 10-85)
  - **Optuna Study**: Creates a study to maximize the objective function using the Tree-structured Parzen Estimator (`TPESampler`) and the `MedianPruner` to stop underperforming trials early.
  - **Objective Function**:
    - Suggests parameter ranges for each model family (e.g. regularizations, max depth, estimators).
    - Sets up a 5-fold `StratifiedKFold` cross-validation loop on the training set.
    - Fits the model and calculates the validation set average precision score (PR-AUC) for each fold.
    - Returns the mean validation PR-AUC across all folds.
  - **Result**: Returns the best hyperparameter set found during the search.

#### 3. Connections
- **Called by**: [scripts/train_all.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/train_all.py) when the `--tune` flag is enabled.

#### 4. Design Patterns & Architectural Choices
- **Cross-Validation**: Using Stratified K-Fold cross-validation inside the tuning loop prevents overfitting to a single validation split during parameter optimization.

---

### [src/models/registry.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/models/registry.py)

#### 1. Purpose
Identifies the best-performing model across all MLflow experiments and promotes it to the `"Production"` stage in the Model Registry.

#### 2. Top-to-Bottom Code Walkthrough
- **`promote_champion_model(model_name)`** (Lines 4-65)
  - **Step 1**: Connects to the MLflow server using `MlflowClient`.
  - **Step 2**: Loops through all experiments and queries runs sorted by `metrics.pr_auc DESC`.
  - **Step 3**: Compares the top runs from each experiment to find the overall best run.
  - **Step 4**: Registers the model using `mlflow.register_model` under the name `readmission_champion`.
  - **Step 5**: Calls `client.transition_model_version_stage` to transition the new model version to `"Production"` and archives older versions.
  - **Fallback**: Catches exceptions during stage transition (which can happen if running MLflow without a SQL database backend) while keeping the model registered.

#### 3. Connections
- **Called by**: Automated orchestration scripts at the end of the training pipeline.

---

### [scripts/train_all.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/train_all.py)

#### 1. Purpose
The master training script that orchestrates preprocessing, runs classical and deep learning training loops, logs parameters and metrics to MLflow, and triggers champion promotion.

#### 2. Top-to-Bottom Code Walkthrough
- **MLflow Tracking Setup** (Lines 28-40)
  - **What**: Configures the MLflow tracking URI, falling back to the local `./mlruns` directory if the remote server is offline.
- **`train_classical_models(...)`** (Lines 42-124)
  - Trains Logistic Regression, Random Forest, and XGBoost sequentially.
  - Runs Optuna tuning if the `--tune` flag is set.
  - Computes validation and test metrics (Accuracy, F1, PR-AUC, ROC-AUC).
  - Logs parameters, metrics, performance plots (Confusion Matrix, ROC, and PR curves), and model binaries to MLflow under the `classical_ml` experiment.
- **`train_ann_model(...)`** (Lines 125-227)
  - Trains the Keras ANN model.
  - Sets up training callbacks:
    - `EarlyStopping`: Stops training if validation loss does not improve for 10 epochs.
    - `ReduceLROnPlateau`: Halves the learning rate if validation loss plateaus.
    - `ModelCheckpoint`: Saves the best model weights to `best_ann.keras`.
  - Logs parameters, metrics, performance plots, and the model binary to MLflow under the `deep_learning` experiment.
- **`main()`** (Lines 228-344)
  - Parses command-line arguments (`--model-type`, `--tune`, `--trials`).
  - Checks for preprocessed datasets in `data/processed/`. If missing, it runs the data preparation pipeline (imputation, encoding, split, SMOTE).
  - Executes the requested training function.
  - Calls `promote_champion_model()` to register and promote the best run.

#### 3. Connections
- **Calls**: Preprocessors, splitters, model builders, tuners, and registry functions.
- **Called by**: Command line executions or DVC pipeline stages.

---

### [src/explainability/shap_explainer.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/explainability/shap_explainer.py)

#### 1. Purpose
Generates local SHAP explanations for predictions, dynamically adapting to tree, linear, or deep neural models, and employs K-Means clustering to speed up background referencing.

#### 2. Top-to-Bottom Code Walkthrough
- **`get_shap_explainer(model, X_background)`** (Lines 15-39)
  - **K-Means Background Sampling**: If `len(X_background) > 50`, invokes `shap.kmeans(X_background, 50)` to generate 50 representative cluster centroids. This optimizes SHAP execution speed (especially for Keras DeepExplainer and KernelExplainer) while preserving accuracy.
  - **DenseData Array Extraction**: Converts the summarized `DenseData` object returned by `shap.kmeans` into a standard NumPy float32 array using `.data` if it exists.
  - **Selector**:
    - **Random Forest / XGBoost**: Uses `shap.TreeExplainer`.
    - **Logistic Regression / Stacking Classifier**: Uses `shap.LinearExplainer` (with K-Means background array).
    - **Keras ANN**: Uses `shap.DeepExplainer` (with K-Means background array).
    - **Fallback**: Uses `shap.KernelExplainer` routing outputs via `predict_proba`.
- **`explain_patient_shap(model, X_background, patient_preprocessed)`** (Lines 41-96)
  - Evaluates local Shapley feature contributions relative to the `base_value`, adjusting shapes for multi-dimensional classification arrays.

#### 3. Connections
- **Called by**: Background API task workers.

---

### [src/explainability/lime_explainer.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/explainability/lime_explainer.py)

#### 1. Purpose
Generates local LIME tabular explanations for patient predictions.

#### 2. Top-to-Bottom Code Walkthrough
- **`explain_patient_lime(model, X_train, patient_preprocessed)`** (Lines 11-47)
  - **Prediction Wrapper**:
    - For Keras ANN models, it wraps prediction outputs into a two-column array representing negative and positive class probabilities:
      ```python
      def predict_fn(x):
          preds = model.predict(x.astype(np.float32), verbose=0)
          return np.hstack([1.0 - preds, preds])
      ```
    - For classical models, it uses the standard `predict_proba` method.
  - **Explainer Setup**: Instantiates a `LimeTabularExplainer` using training feature names and data distributions.
  - **Explanation**: Computes the local explanation for the patient instance, highlighting the top 8 contributing features, and returns the result rendered as an interactive HTML page.

#### 3. Connections
- **Called by**: The API explanation route (`/explain/{patient_id}`).

---

### [dashboard/app.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/app.py)

#### 1. Purpose
The Streamlit clinical dashboard frontend. It renders inputs, risk cards, interactive waterfalls, LIME explanation frames, a What-If sandbox, and bulk upload metrics.

#### 2. Top-to-Bottom Code Walkthrough
- **Visual Contrast Form Overrides**: Corrects input box visual overlays under dark theme environments by removing raw `clinical-card` wrappers and placing headers directly inside `st.form`.
- **Navigation Page Logic**:
  - **Score Patient**:
    - Renders demographic/diagnostic widget controls.
    - Sends inputs to FastAPI `/predict` to get scores and latency.
    - Initiates a polling loop: queries `/explain/{patient_id}` every 500ms until background tasks complete and return LIME/SHAP payloads.
    - **What-If Risk Sandbox**: Includes an expander enabling clinicians to interactively alter variables (e.g. lower A1C or reduce hospital days) and instantly re-run predictions.
  - **Bulk Upload**:
    - Validates CSV headers. Evaluates records asynchronously.
    - Renders cohort metrics (e.g. risk distributions, high-risk patient rates) using interactive Plotly pie charts and histograms.
  - **Model Comparison**: Displays comparative leadership metrics.

#### 3. Connections
- **Calls**: Streamlit components and API endpoints.

#### 4. Design Patterns & Architectural Choices
- **Reactive Polling**: Streamlit session state handles non-blocking status calls to fetch asynchronous explainer metrics when they become available.
- **Interactive Sandbox**: Encourages clinical scenario testing without requiring page reloads.

---

### [dashboard/styles.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/styles.py)

#### 1. Purpose
Injects a clinical design system into the Streamlit frontend, overriding default styles with tailored fonts, colors, and layout rules.

#### 2. Top-to-Bottom Code Walkthrough
- **Design Tokens**:
  - Main colors: Navy (`#0F2238`), Teal (`#2A9D8F`), and Amber (`#E76F51`).
  - Typography: Source Serif 4 (headings), IBM Plex Sans (body text), and IBM Plex Mono (metrics).
- **CSS Classes**:
  - `.clinical-card`: Styled card blocks with thin borders (`#DDDAD3`) and no shadows.
  - `.risk-badge`: Colored status chips indicating low, medium, or high risk.
  - `table`, `th`, `td`: CSS overrides to clean up and format the comparison tables.

---

### [dashboard/components/risk_card.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/components/risk_card.py)

#### 1. Purpose
Renders clean metrics cards and risk dials to display predicted risk scores, tiers, and latency.

#### 2. Top-to-Bottom Code Walkthrough
- **`render_risk_card(score, tier, inference_ms)`** (Lines 12-59): Injects custom HTML to render a metric card. The card features a left highlight bar color-coded to the patient's risk tier and displays the latency and decision thresholds.
- **`render_gauge_chart(score, tier)`** (Lines 60-117): Renders a horizontal risk dial. The dial uses colored bands representing low, medium, and high risk ranges, with an indicator needle showing the patient's score.

#### 3. Connections
- **Called by**: The single patient assessment page in the Streamlit app.

---

### [dashboard/components/shap_chart.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/components/shap_chart.py)

#### 1. Purpose
Renders interactive horizontal bar charts using Plotly to visualize SHAP feature contributions.

#### 2. Top-to-Bottom Code Walkthrough
- **`render_patient_shap_chart(shap_values, base_value)`** (Lines 5-66):
  - Sorts features by their absolute SHAP values and selects the top 10.
  - Color-codes bars: Amber-Red (`#E76F51`) for features that increase risk (positive values) and Teal (`#2A9D8F`) for features that decrease risk (negative values).
  - Renders a horizontal bar chart mapping features to their contribution values.
- **`render_global_importance_chart()`** (Lines 67-117):
  - Renders a horizontal bar chart showing static global feature importances as a fallback if patient-level explanations fail.

#### 3. Connections
- **Called by**: The single patient explanation section in the Streamlit app.

---

### [dashboard/components/leaderboard.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/dashboard/components/leaderboard.py)

#### 1. Purpose
Renders the comparison leaderboard table and visualizes ROC curves for the top-performing models.

#### 2. Top-to-Bottom Code Walkthrough
- **`render_leaderboard(models_data)`** (Lines 7-102)
  - Displays a warning if no models have been registered.
  - Converts model metrics into a DataFrame and displays it as a styled table, highlighting the champion model.
  - Plots comparative ROC curves for the top 3 models using the design system's colors.
  - **Mock Curves**: Generates smooth ROC curves based on each model's ROC-AUC score for visualization purposes:
    ```python
    x = [0.0, 0.1, 0.25, 0.5, 1.0]
    y = [0.0, min(1.0, auc * 0.8), min(1.0, auc * 0.95), min(1.0, auc * 1.05), 1.0]
    ```

#### 3. Connections
- **Called by**: The model comparison tab in the Streamlit app.

---

### [src/utils/config.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/src/utils/config.py)

#### 1. Purpose
Resolves absolute system paths and loads configurations from `params.yaml`.

#### 2. Top-to-Bottom Code Walkthrough
- **`load_params()`** (Lines 8-14): Reads and parses `params.yaml`. Raises an error if the file is missing.
- **Path Resolution**: Dynamically defines absolute paths for raw data, processed data, and serialized models based on the project's root directory, ensuring paths resolve correctly across different environments (e.g. Windows hosts vs. Linux containers).
- **Directory Creation**: Automatically creates data and model directories if they do not exist.

#### 3. Connections
- **Called by**: Preprocessors, splitters, training scripts, and API lifecycles to configure settings and resolve paths.

---

### [params.yaml](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/params.yaml)

#### 1. Purpose
The central configuration file defining data parameters, training settings, and model hyperparameters.

#### 2. Details
- **`data`**: Set data paths and split sizes (`test_size: 0.15`, `val_size: 0.15`).
- **`models`**: Configures hyperparameter baselines for classical models (e.g., L2 penalties for Logistic Regression, evaluation metrics and pos weights for XGBoost).
- **`ann`**: Defines the neural network structure (layer sizes, dropout rates) and training configurations (learning rates, batch sizes, epochs, and early stopping patience).

---

### [requirements.txt](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/requirements.txt)

#### 1. Purpose
Defines Python packages and versions needed to run the project.

> [!NOTE]
> - **Typo in httpx**: Line 31 specifies `httpx2>=2.5.0`. There is no public release for a package named `httpx2`. This is a typo for `httpx` (which is imported in test modules).

---

### [docker-compose.yml](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/docker-compose.yml)

#### 1. Purpose
Orchestrates containerization, setting up network routing, cache stores, and volume mounts for MLflow, Redis, FastAPI, and Streamlit dashboard services.

#### 2. Details
- **`mlflow` service**: Exposes tracking server on port `5000` and maps local project `./mlruns` directory to `/app/mlruns` in container.
- **`redis` service**: Spines up `redis:alpine` service on port `6379` to cache explanation states and patient inputs.
- **`api` service**: Mounts `./mlruns:/app/app/mlruns` volume, exposes port `8000`, establishes dependency on `mlflow` and `redis` services.
- **`dashboard` service**: Exposes Streamlit dashboard on port `8501` and connects to the API network.

---

## 4. System-Wide Request Dataflow

The diagram below traces the end-to-end dataflow when a clinician submits a patient profile for scoring and explanation:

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
    
    Note over API: Store df_raw and df_preprocessed<br/>in predictions_store under UUID patient_id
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

---

## 5. Walkthrough of Advanced Monitoring, Fairness & Infrastructure Components

### [scripts/detect_drift.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/detect_drift.py)
* **Purpose**: Compares covariate input distributions and prediction target shifts against training data.
* **Logic**:
  * Loads processed train split as reference distribution and test split as current distribution.
  * Compiles `DataDriftPreset` and `TargetDriftPreset` from Evidently AI.
  * Exports report directly to `dashboard/drift_report.html` to be rendered inside the dashboard.

### [scripts/analyze_fairness.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/analyze_fairness.py)
* **Purpose**: Slices model predictions across demographic groups to verify performance equity.
* **Logic**:
  * Resolves one-hot dummy arrays (like `race_Caucasian`, `gender_Male`) mapped using scaled numerical thresholds (`> 0` and `< 0`).
  * Computes group sizes ($n$), accuracy, ROC-AUC, selection rates, and Demographic Parity Ratios.
  * Outputs statistics in a structured JSON file `data/fairness_metrics.json` to prevent small-sample sizes from causing bias false alarms.

### [scripts/benchmark_latency.py](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/scripts/benchmark_latency.py)
* **Purpose**: Performs concurrent load tests of the scoring route to monitor latency parameters.
* **Logic**:
  * Issues 20 requests across 3 concurrent threads to `/predict`.
  * Computes and logs minimum, P50, P90, P95, and maximum profiles for both **Client Round-Trip Latency** and **API Internal Inference Latency**.
  * Outputs detailed GIL contention and multi-worker scaling analysis to guide production setups.

### [.github/workflows/ci.yml](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/.github/workflows/ci.yml)
* **Purpose**: GitHub Actions CI workflow to automate code formatting and testing logic.
* **Logic**:
  * Installs pinned dependencies inside the runner environment.
  * Executes format checking via `ruff format --check .` and syntax audits via `ruff check .`.
  * Runs the unit test suite (`pytest tests/ -v`).

### [terraform/main.tf](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/terraform/main.tf)
* **Purpose**: Provision GCP components automatically.
* **Logic**:
  * Declares Artifact Registry repositories for Docker containers.
  * Configures GCS buckets to host MLflow runs, IAM user policies, and target Cloud Run api and dashboard microservice endpoints.

### [DEPLOYMENT.md](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/DEPLOYMENT.md) & [MODEL_CARD.md](file:///d:/PROJECT%20REPOS/Patient%20Readmission%20Risk%20Predictor/MODEL_CARD.md)
* **Purpose**: Deployment instruction manual and model ethical audit card.
* **Logic**:
  * `DEPLOYMENT.md` maps building, pushing, secrets configs, and Terraform runs on GCP and AWS.
  * `MODEL_CARD.md` defines target demographics, model parameters, splits, and limitations for care planning audits.
