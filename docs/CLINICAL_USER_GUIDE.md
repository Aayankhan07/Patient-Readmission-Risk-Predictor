# 🩺 Clinical User Guide & Dashboard Manual

This user guide provides instructions for hospital clinicians, care coordinators, and discharge planners using the **Patient Readmission Risk Predictor (PRRP)** Streamlit dashboard.

---

## 1. Executive Summary & Purpose

The PRRP platform is a clinical decision support tool designed to assist healthcare providers in identifying diabetic patients at high risk of hospital readmission within 30 days of discharge.

> [!IMPORTANT]
> **Clinical Disclaimer**: PRRP is intended to augment clinical judgment, not replace it. All predictions should be evaluated alongside full patient clinical charts and physician assessments.

---

## 2. Dashboard Navigation Overview

Access the Streamlit Dashboard by navigating to `http://localhost:8501` in your web browser.

The interface is organized into five specialized tabs:

```
 ┌─────────────────────────────────────────────────────────────────────────────────────────┐
 │                           PRRP CLINICIAN DASHBOARD                                       │
 ├───────────────────┬───────────────────┬───────────────────┬─────────────┬───────────────┤
 │ 🎯 Single Patient │ 💡 Explainability │ 📦 Bulk Batch CSV │ 📈 Model    │ 📋 Audit      │
 │    Risk Scoring   │    (SHAP & LIME)  │    Assessment     │ Leaderboard │ Compliance Log│
 └───────────────────┴───────────────────┴───────────────────┴─────────────┴───────────────┘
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

| Risk Tier | Score Range | Color Code | Clinical Action Recommendation |
| :--- | :---: | :---: | :--- |
| **Low Risk** | $< 35\%$ | 🟢 Teal | Standard discharge instructions and routine follow-up. |
| **Medium Risk** | $35\% - 65\%$ | 🟡 Amber | Scheduled primary care follow-up within 7 days & med reconciliation. |
| **High Risk** | $> 65\%$ | 🔴 Red | Priority transition care plan: home health nurse visit, post-discharge telehealth call within 48h, and intensive pharmacist medication review. |

---

### 💡 Tab 2: Explainable AI Diagnostics (SHAP & LIME)

Provides transparent insight into *why* the model assigned a specific risk score to a patient.

1. **SHAP Waterfall / Bar Chart**:
   * **Red Bars (Positive Impact)**: Factors increasing the patient's readmission risk (e.g., high number of prior inpatient visits, long hospital stay).
   * **Blue Bars (Negative Impact)**: Factors protective against readmission (e.g., active medication adjustment, younger age group).
2. **Top 3 Risk Drivers Summary**: Highlights the 3 primary clinical factors driving the risk score.
3. **LIME Local Tabular Explanation**: Interactive HTML iframe presenting local linear feature weight approximations.

---

### 📦 Tab 3: Bulk Batch CSV Assessment

Designed for discharge planning teams managing morning discharge rosters across hospital wards.

1. **Upload CSV File**: Drag and drop a patient encounter CSV file formatted with required feature columns.
2. **Automatic Risk Stratification**:
   * Displays summary cards showing total patients scored and headcount broken down by High, Medium, and Low risk tiers.
3. **Export Results**: Click "Download Scored Patients CSV" to download the roster populated with predicted risk scores and risk categories for care management assignment.

---

### 📈 Tab 4: Model Leaderboard & Governance

Presents transparency into the underlying machine learning models currently deployed.

* **Champion Model Tag**: Highlights the active model serving live inference (e.g. Stacking Classifier).
* **Performance Metrics Table**: Displays comparative PR-AUC, ROC-AUC, F1-Score, and Accuracy benchmarks across evaluated model candidates.

---

### 📋 Tab 5: Audit & Compliance Log

Maintains regulatory audit compliance for hospital quality oversight committees.

* **Real-time Query Table**: Displays timestamped logs of every patient risk score calculated on the system.
* **Search & Filter**: Filter audit records by Risk Tier (`high`, `medium`, `low`) or search by Patient ID.
