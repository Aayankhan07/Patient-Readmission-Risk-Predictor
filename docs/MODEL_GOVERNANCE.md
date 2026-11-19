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
│ • Stacking Classifier (ensemble)         │   - Early Stopping Callback   │
│   - Base: LR + RF + XGBoost              │                               │
│   - Meta: Logistic Regression            │                               │
└──────────────────────────────────────────┴───────────────────────────────┘
```

### Stacking Classifier Architecture (ensemble candidate)
The stacking model is a 2-stage ensemble. It is **not** automatically the champion:
the registered champion is the candidate with the best validation PR-AUC among the
models trained on the current cohort (see the generated table in §3 and
[MODEL_CARD.md](MODEL_CARD.md) for the model currently served):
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

Performance is generated from artifacts, never typed by hand. The block below is
written by `python -m scripts.render_model_card`, which reads
`reports/eval_<run_id>.json` (the evaluation harness) and
`models/serving_metadata.json` (the registered champion).

**Method.** UCI *Diabetes 130-US hospitals* cohort (101,766 raw encounters),
filtered to encounters that could be readmitted, split **by patient** into
70/15/15, evaluated with 5-fold patient-grouped stratified cross-validation and a
single 15% holdout. Preprocessing is refitted inside every fold, no resampling is
applied, and uncertainty is a 95% stratified bootstrap interval. Probabilities
are Platt-calibrated on half the validation split; the decision threshold is
chosen on the other half by maximising F2 (a screening objective that weights
recall twice as heavily as precision). Full details and the cohort flow are in
[MODEL_CARD.md](MODEL_CARD.md).

<!-- BEGIN GENERATED PERFORMANCE -->
### Generated performance (do not edit)

Source: `reports/eval_fef8c177d5274294a1a0979865ad8315.json`, rendered
2026-11-19 20:45 UTC.

| Model | CV PR-AUC (mean ± sd) | Holdout PR-AUC (95% CI) | ROC-AUC (95% CI) | Brier | Recall @ chosen threshold | Precision @ chosen threshold | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression` | 0.201 ± 0.010 | 0.183 (0.171–0.197) | 0.629 (0.614–0.643) | 0.095 | 0.225 (369/1642) | 0.212 | 0.162 |
| `xgboost` | 0.195 ± 0.008 | 0.192 (0.180–0.208) | 0.641 (0.626–0.656) | 0.095 | 0.237 (389/1642) | 0.238 | 0.165 |
| `majority_class` (reference) | — | 0.113 (base rate) | 0.500 | — | 0.000 | 0.113 | — |

**Served champion:** `logistic_regression` (run `f235bc50`), threshold **0.138** (maximise recall subject to precision >= 0.231 (2x prevalence, floor 0.231)), holdout recall 0.285, precision 0.194.

> [!NOTE]
> These values are measured on the UCI cohort with a patient-level split. They
> supersede every earlier figure in this document. Regenerate with
> `python -m scripts.render_model_card`.
<!-- END GENERATED PERFORMANCE -->

> [!WARNING]
> These figures describe a retrospective model trained on 1999–2008 data from a
> single US health system. They are not a clinical validation, and the model has
> not been deployed or prospectively evaluated. Read the limitations in
> [MODEL_CARD.md](MODEL_CARD.md) before quoting any number.

---

## 4. Clinical Model Card

### 🎯 Intended Clinical Use
* **Primary users:** Hospital care coordinators, discharge planners, and attending clinicians.
* **Intended application:** A decision-support assistant that flags diabetic inpatient encounters with elevated 30-day readmission risk prior to discharge, helping teams target post-discharge transition care plans.
* **Out-of-scope uses:**
  - Direct automated denial or approval of hospital discharge.
  - Non-diabetic patient populations.
  - Direct patient self-diagnosis without medical oversight.

> [!IMPORTANT]
> **Clinical disclaimer:** PRRP is a decision-support assistant, not a standalone clinical decision. It is intended to augment clinical judgment, not replace it. Risk tiers are tool thresholds, not clinical orders, and predictions should be evaluated alongside the full patient chart and clinician assessment.

### Risk tiers used in the frontend

The frontend translates the model's predicted readmission probability into three bands. These are tool thresholds, not clinical directives:

| Risk tier | Predicted probability | Dashboard color |
| :--- | :--- | :--- |
| Low risk | below 35% | Teal |
| Medium risk | 35% to 65% | Amber |
| High risk | above 65% | Red |

---

### ⚖️ Subgroup Fairness & Demographic Audit

Evaluating global model performance without demographic slicing can conceal algorithmic bias. `src/evaluation/evaluation.py` computes subgroup metrics with a sample-size reliability floor inside the main evaluation report, and `scripts/check_fairness_gate.py` enforces tolerances on them. The **Fairness & Drift** page renders those API-sourced numbers.

**Current state (measured on the real cohort).** `scripts/run_evaluation.py` now reports subgroup performance on the 14,955-encounter holdout, with a reliability floor of 30 patients / 10 positives per group. Full tables are in [MODEL_CARD.md](MODEL_CARD.md) §4. The headline finding is **not** a clean bill of health: the equal-opportunity gap (max−min recall across reliable groups) is **0.206 for race**, **0.185 for age band**, and **0.032 for gender**. The "Unknown race" slice (n=322) has the weakest recall (0.050) and PR-AUC (0.060), and Hispanic patients (n=313) sit at recall 0.130 versus 0.256 for African American patients.

`data/fairness_metrics.json` and `scripts/analyze_fairness.py` are the older, separate audit path; they predate the patient-level split and should be treated as superseded until they are regenerated. Enforcing a fairness tolerance in the promotion step (fail the promotion if a reliable subgroup exceeds a defined gap) remains a P2 item in [PROJECT_REVIEW.md](../PROJECT_REVIEW.md) §10.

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
