# 🩺 Clinical User Guide & Dashboard Manual

This user guide provides instructions for hospital clinicians, care coordinators, and discharge planners using the **Patient Readmission Risk Predictor (PRRP)** web frontend (`web/`, Next.js).

---

## 1. Executive Summary & Purpose

The PRRP platform is a clinical decision-support tool designed to assist healthcare providers in identifying diabetic patients at elevated risk of hospital readmission within 30 days of discharge.

> [!IMPORTANT]
> **Clinical disclaimer:** PRRP is a decision-support assistant, not a standalone clinical decision. It is intended to augment clinical judgment, not replace it. All predictions should be evaluated alongside the full patient chart and the clinician's own assessment. Risk tiers are tool thresholds, not clinical orders.

---

## 2. Dashboard Navigation Overview

Access the Streamlit Dashboard by navigating to `http://localhost:8501` in your web browser.

The interface is organized into five pages, selected from the sidebar:

```
PRRP CLINICIAN DASHBOARD
├── 1. Score Patient          single-patient risk card, calibration scale,
│                             what-if sandbox, SHAP chart and LIME panel
├── 2. Bulk Upload            CSV validation, per-row scoring, cohort summary,
│                             downloadable scored roster, high-risk alert
├── 3. Model Comparison       champion leaderboard from MLflow, metrics detail
├── 4. Fairness & Drift       subgroup audit (static JSON) + Evidently report
└── 5. About                  methodology and decision-support disclaimer
```

---

## 3. Tab-by-Tab User Instructions

### 🎯 Tab 1: Single Patient Risk Scoring

Allows clinicians to evaluate readmission risk for an individual patient prior to hospital discharge.

1. **Enter Clinical Data**:
   * **Demographics**: Select Age bracket (e.g. `[60-70)`), Gender, and Race.
   * **Hospitalization**: Enter Time in Hospital (days), Number of Lab Procedures, Diagnoses count, and Inpatient/Emergency visits in the previous 12 months.
   * **Medication Profile**: Select active diabetic medications (e.g. Insulin, Metformin, Glipizide) and whether dosages were adjusted during stay.
2. **Click "Calculate Risk Score"**:
   * The dashboard queries the FastAPI backend and displays a real-time risk score ($0.0\% - 100.0\%$).
3. **Interpret the Risk Gauge Dial**:

| Risk tier | Score range | Color | What it means |
| :--- | :--- | :--- | :--- |
| Low risk | below 35% | Teal | Lower estimated readmission probability. Standard discharge instructions and routine follow-up are usually appropriate. |
| Medium risk | 35% to 65% | Amber | Moderate estimated readmission probability. Consider scheduled primary care follow-up within 7 days and medication reconciliation. |
| High risk | above 65% | Red | Higher estimated readmission probability. Consider a priority transition care plan, such as a home health nurse visit, a post-discharge telehealth call within 48 hours, and a pharmacist medication review. |

---

### 💡 Inside Tab 1: Explainable AI Diagnostics (SHAP & LIME)

Provides transparent insight into *why* the model assigned a specific risk score to a patient.

1. **SHAP Waterfall / Bar Chart**:
   * **Red Bars (Positive Impact)**: Factors increasing the patient's readmission risk (e.g., high number of prior inpatient visits, long hospital stay).
   * **Blue Bars (Negative Impact)**: Factors protective against readmission (e.g., active medication adjustment, younger age group).
2. **Top 3 Risk Drivers Summary**: Highlights the 3 primary clinical factors driving the risk score.
3. **LIME Local Tabular Explanation**: Interactive HTML iframe presenting local linear feature weight approximations.

---

### 📦 Tab 2: Bulk Upload (Batch CSV Assessment)

Designed for discharge planning teams managing morning discharge rosters across hospital wards.

1. **Upload CSV File**: Drag and drop a patient encounter CSV file formatted with required feature columns.
2. **Automatic Risk Stratification**:
   * Displays summary cards showing total patients scored and headcount broken down by High, Medium, and Low risk tiers.
3. **Export Results**: Click "Download Scored Patients CSV" to download the roster populated with predicted risk scores and risk categories for care management assignment.

---

### 📈 Tab 3: Model Comparison (Leaderboard & Methodology)

Presents transparency into the underlying machine learning models currently deployed.

* **Champion Model Tag**: Highlights the active model serving live inference (e.g. Stacking Classifier).
* **Performance Metrics Table**: Displays comparative PR-AUC, ROC-AUC, F1-Score, and Accuracy benchmarks across evaluated model candidates.

---

### ⚖️ Tab 4: Fairness & Drift Monitoring

Reads precomputed compliance artifacts produced by offline scripts; it does not run them.

* **Subgroup Fairness**: Displays race and gender slices (accuracy, ROC-AUC, selection rate, demographic parity ratio) with sample counts and inline reliability warnings when a subgroup is too small to be meaningful.
* **Data & Prediction Drift**: Renders the latest drift report (`reports/drift_latest.json`) produced by `python -m scripts.monitor_drift`, including PSI per clinical feature and the outcome-calibration gap.

> [!NOTE]
> The audit trail is readable at `/audit`: the newest 50 hash-chained events plus chain verification. There is no edit or delete path, and patient references are hashed.

---

### ℹ️ Tab 5: About

Summarises the modelling approach, the decision-support disclaimer, and the fact that predictions are computed statelessly.
