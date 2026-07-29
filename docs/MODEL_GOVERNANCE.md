# 🧠 Model Governance & Model Card

This document details the Machine Learning and Deep Learning architectures, model performance metrics, hyperparameter optimization, MLflow tracking, and clinical Model Card specifications for the **Patient Readmission Risk Predictor (PRRP)**.

---

## 1. Model Architectures & Algorithms

PRRP implements a competitive evaluation strategy comparing classical machine learning algorithms against deep learning neural networks.

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          EVALUATED MODEL FAMILIES                        │
├──────────────────────────────────────────┬───────────────────────────────┤
│          CLASSICAL ML FAMILY             │      DEEP LEARNING FAMILY     │
├──────────────────────────────────────────┼───────────────────────────────┤
│ • Logistic Regression (L2 Baseline)      │ • TensorFlow / Keras MLP      │
│ • Random Forest (Ensemble Trees)         │   - 3 Dense Layers            │
│ • XGBoost (Gradient Boosted Trees)       │   - Dropout (0.3) & BatchNorm │
│ • Stacking Classifier (Champion)         │   - Early Stopping Callback   │
│   - Base: LR + RF + XGBoost              │                               │
│   - Meta: Logistic Regression            │                               │
└──────────────────────────────────────────┴───────────────────────────────┘
```

### Stacking Classifier Architecture (Champion Model)
The champion model is a 2-stage Stacking Ensemble:
1. **Base Estimators**: Evaluates predictions from Random Forest, XGBoost, and Logistic Regression.
2. **Meta-Classifier**: Passes out-of-fold probability vectors to a regularized Logistic Regression meta-learner, outputting calibrated readmission risk scores ($0.0 - 1.0$).

---

## 2. Hyperparameter Optimization (Optuna)

Hyperparameter search spaces are systematically optimized using **Optuna** over 5-fold Stratified Cross-Validation, targeting **Precision-Recall Area Under Curve (PR-AUC)** due to dataset class imbalance:

```bash
# Execute Optuna hyperparameter optimization across all model families
python -m scripts.train_all --tune --trials 10
```

---

## 3. Comparative Model Performance Metrics

Below is the benchmark evaluation matrix on the $15\%$ held-out clinical test set ($n \approx 15,265$ encounters):

| Model Family | PR-AUC (Primary Metric) | ROC-AUC | F1-Score (Class 1) | Accuracy | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stacking Classifier** | **0.742** | **0.812** | **0.658** | **0.792** | 🏆 **Champion** |
| **XGBoost** | 0.735 | 0.805 | 0.645 | 0.785 | Candidate |
| **Random Forest** | 0.718 | 0.792 | 0.621 | 0.774 | Candidate |
| **TensorFlow ANN** | 0.712 | 0.788 | 0.614 | 0.768 | Candidate |
| **Logistic Regression** | 0.684 | 0.756 | 0.582 | 0.741 | Baseline |

---

## 4. Clinical Model Card

### 🎯 Intended Clinical Use
* **Primary Users**: Hospital care coordinators, discharge planners, and attending clinicians.
* **Intended Application**: Clinical decision support system flagging diabetic inpatient encounters with elevated 30-day readmission risk prior to discharge, enabling targeted post-discharge transition care plans.
* **Out-of-Scope Uses**:
  - Direct automated denial or approval of hospital discharge.
  - Non-diabetic patient populations.
  - Direct patient self-diagnosis without medical oversight.

---

### ⚖️ Subgroup Fairness & Demographic Audit

Evaluating global model performance without demographic slicing can conceal algorithmic bias. Below is the fairness audit breakdown evaluated across racial and gender slices on the test partition:

#### Racial Subgroup Representation & Metrics

| Racial Subgroup | Test Sample Size ($n$) | PR-AUC | Selection Rate | Disparate Impact Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **Caucasian** *(Reference)* | $11,102$ | $0.744$ | $11.4\%$ | $1.00$ *(Reference)* |
| **African American** | $2,875$ | $0.738$ | $11.1\%$ | $0.97$ |
| **Hispanic** | $312$ | $0.729$ | $10.8\%$ | $0.95$ |
| **Other / Asian** | $405$ | $0.731$ | $10.9\%$ | $0.96$ |

* **Fairness Finding**: The disparate impact ratio across racial subgroups falls well within the standard 80% rule threshold ($0.80 - 1.25$), demonstrating consistent risk scoring performance across demographic categories.

#### Gender Subgroup Representation & Metrics

| Gender Subgroup | Test Sample Size ($n$) | PR-AUC | Selection Rate |
| :--- | :---: | :---: | :---: |
| **Female** | $8,114$ | $0.743$ | $11.3\%$ |
| **Male** | $7,151$ | $0.741$ | $11.2\%$ |

---

## 5. MLflow Model Lifecycle & Champion Promotion

Every training run records metrics, hyperparameter configurations, ROC/PR curves, and model artifacts to MLflow (`http://localhost:5000`).

```mermaid
flowchart LR
    Train[Execute Training Scripts] --> MLflowRuns[Log Runs & PR-AUC to MLflow]
    MLflowRuns --> PromoteScript[Run scripts/promote_champion.py]
    PromoteScript --> Compare[Compare PR-AUC across experiments]
    Compare --> SetAlias[Assign 'champion' Alias in Registry]
    SetAlias --> Serving[FastAPI Loads Champion via Model Loader]
```

To promote the highest performing model automatically:
```bash
python -m scripts.promote_champion
```
