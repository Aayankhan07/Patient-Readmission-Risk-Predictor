# 📊 Data Engineering & DVC Pipeline Specification

This document details the data engineering lifecycle, clinical feature transformations, class imbalance handling, and DVC (Data Version Control) pipeline orchestration in the **Patient Readmission Risk Predictor (PRRP)** platform.

---

## 1. Dataset Provenance & Target Definition

* **Source Dataset**: UCI Clinical Diabetes Database representing 10 years (1999–2008) of clinical care across 130 US hospitals ($101,766$ inpatient encounters).
* **Clinical Criteria**: Inpatient encounters where diabetes was diagnosed, length of stay was between 1 and 14 days, lab tests were performed, and medications were administered.
* **Target Formulation (`readmitted`)**:
  - Binary classification:
    $$\text{Target} = \begin{cases} 1 & \text{if readmitted within 30 days (`<30`)} \\ 0 & \text{if readmitted after 30 days (`>30`) or no readmission (`NO`)} \end{cases}$$
* **Baseline Class Imbalance**: ~11.2% positive class ($1$), ~88.8% negative class ($0$).

---

## 2. Preprocessing Architecture (`ReadmissionPreprocessor`)

The feature pipeline is encapsulated inside `ReadmissionPreprocessor` (`src/data/preprocessor.py`) to guarantee identical transformations during both batch training and real-time API inference.

```
┌─────────────────┐      ┌─────────────────────┐      ┌────────────────────┐      ┌──────────────────┐
│  Raw Clinical   │ ───▶ │ Missing Imputation  │ ───▶ │ Numerical Scaling  │ ───▶ │ Categorical OHE  │
│  DataFrame      │      │  '?' ──▶ 'Unknown'  │      │   StandardScaler   │      │  pd.get_dummies  │
└─────────────────┘      └─────────────────────┘      └────────────────────┘      └────────┬─────────┘
                                                                                           │
                                                                                           ▼
                                                                                  ┌──────────────────┐
                                                                                  │ Model Matrix     │
                                                                                  │ (X_train, X_test)│
                                                                                  └──────────────────┘
```

### Preprocessing Transformations

1. **Missing Value Standardisation**:
   - Replaces `?` strings with explicit `'Unknown'` categories for categorical variables (`race`, `payer_code`, `medical_specialty`).
   - Imputes numeric clinical laboratory features using median values from the training split.

2. **Ordinal Age Numerical Encoding**:
   - Transforms age brackets (e.g. `[60-70)`) into continuous median age scalars ($65.0$).

3. **Clinical Interaction Features**:
   - `service_utilization`: Sum of previous hospital visits (`number_outpatient` + `number_emergency` + `number_inpatient`).
   - `med_change_count`: Count of diabetes medication adjustments during hospitalization.
   - `num_med_active`: Total active diabetic drugs prescribed to patient.

4. **One-Hot Categorical Encoding & Alignment**:
   - One-hot encodes diagnostic ICD-9 codes (`diag_1`, `diag_2`, `diag_3`), admission sources, and medication change statuses (`Up`, `Down`, `Steady`, `No`).
   - Saves feature columns to `preprocessor.pkl` to enforce feature matrix column alignment during inference.

---

## 3. Resampling Strategy for Class Imbalance

To prevent models from biasing toward the majority class ($88.8\%$), training sets are resampled using **SMOTE (Synthetic Minority Over-sampling Technique)**:

```python
from imblearn.over_sampling import SMOTE

# Applied exclusively to training partitions (never validation or test sets)
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
```

* **Validation & Test Integrity**: SMOTE is strictly isolated to training folds to prevent data leakage into evaluation splits.

---

## 4. DVC Pipeline Orchestration (`dvc.yaml`)

DVC orchestrates data preprocessing, model fitting, and evaluation stages. Running `dvc repro` executes the DAG dependency graph:

```mermaid
graph TD
    DataRaw[data/raw/diabetic_data.csv] --> StagePrepare[Stage 1: prepare]
    Params[params.yaml] --> StagePrepare
    
    StagePrepare --> DataProcessed[data/processed/train.csv, test.csv]
    StagePrepare --> PreprocessorPkl[models/preprocessor.pkl]
    
    DataProcessed --> StageClassical[Stage 2: train_classical]
    PreprocessorPkl --> StageClassical
    Params --> StageClassical
    
    DataProcessed --> StageANN[Stage 3: train_ann]
    PreprocessorPkl --> StageANN
    Params --> StageANN
    
    StageClassical --> MLflowRegistry[MLflow Experiment Tracking]
    StageANN --> MLflowRegistry
```

### DVC Stage Definitions

1. **`prepare`**:
   * **Command**: `python -m src.data.prepare_data --config params.yaml`
   * **Inputs**: `data/raw/diabetic_data.csv`
   * **Outputs**: `data/processed/X_train.csv`, `data/processed/y_train.csv`, `data/processed/X_test.csv`, `data/processed/y_test.csv`, `models/preprocessor.pkl`

2. **`train_classical`**:
   * **Command**: `python -m src.models.train_classical --config params.yaml`
   * **Inputs**: `data/processed/`, `models/preprocessor.pkl`
   * **Outputs**: Model artifacts for Logistic Regression, Random Forest, XGBoost, and Stacking Ensemble logged to MLflow.

3. **`train_ann`**:
   * **Command**: `python -m src.models.train_ann --config params.yaml`
   * **Inputs**: `data/processed/`
   * **Outputs**: TensorFlow Keras Neural Network model artifacts logged to MLflow.

---

## 5. DVC Commands

```bash
# Reproduce full ML pipeline end-to-end
dvc repro

# Show pipeline dependency DAG graph
dvc dag

# Inspect pipeline execution status
dvc status
```
