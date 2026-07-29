# 🔌 API Documentation & Schema Reference

The **Patient Readmission Risk Predictor (PRRP)** backend is built with FastAPI. It provides high-performance, asynchronous REST API endpoints for real-time risk scoring, model telemetry, background explainability computation (SHAP & LIME), and clinical audit logs.

---

## 1. Overview & Interactive Documentation

* **Base URL**: `http://localhost:8000`
* **OpenAPI Interactive Docs (Swagger)**: `http://localhost:8000/docs`
* **ReDoc Specification**: `http://localhost:8000/redoc`

---

## 2. API Endpoints

### 🩺 Health & Telemetry

#### `GET /health`
Verifies API operational status and confirms whether the preprocessor and champion inference model are loaded.

* **Response (200 OK)**:
```json
{
  "status": "ok",
  "model_loaded": true,
  "preprocessor_loaded": true,
  "version": "1.0.0"
}
```

---

#### `GET /models`
Queries MLflow tracking server and returns performance metrics for all registered and evaluated models.

* **Response (200 OK)**:
```json
{
  "models": [
    {
      "name": "Stacking Classifier",
      "stage": "Production",
      "pr_auc": 0.742,
      "roc_auc": 0.812,
      "f1": 0.658,
      "accuracy": 0.792,
      "is_champion": true
    },
    {
      "name": "XGBoost",
      "stage": "Archived",
      "pr_auc": 0.735,
      "roc_auc": 0.805,
      "f1": 0.645,
      "accuracy": 0.785,
      "is_champion": false
    }
  ]
}
```

---

### 🔮 Inference & Risk Scoring

#### `POST /predict`
Accepts single patient encounter features, performs preprocessing, evaluates the active champion model, writes to the audit database, and queues an asynchronous background XAI explanation task.

* **Request Body (`PatientInput`)**:
```json
{
  "race": "Caucasian",
  "gender": "Female",
  "age": "[60-70)",
  "admission_type_id": 1,
  "discharge_disposition_id": 1,
  "admission_source_id": 7,
  "time_in_hospital": 4,
  "num_lab_procedures": 45,
  "num_procedures": 1,
  "num_medications": 15,
  "number_outpatient": 0,
  "number_emergency": 0,
  "number_inpatient": 1,
  "number_diagnoses": 7,
  "max_glu_serum": "None",
  "A1Cresult": ">8",
  "metformin": "No",
  "repaglinide": "No",
  "nateglinide": "No",
  "chlorpropamide": "No",
  "glimepiride": "No",
  "acetohexamide": "No",
  "glipizide": "Steady",
  "glyburide": "No",
  "tolbutamide": "No",
  "pioglitazone": "No",
  "rosiglitazone": "No",
  "acarbose": "No",
  "miglitol": "No",
  "troglitazone": "No",
  "tolazamide": "No",
  "examide": "No",
  "citoglipton": "No",
  "insulin": "Up",
  "glyburide-metformin": "No",
  "glipizide-metformin": "No",
  "glimepiride-pioglitazone": "No",
  "metformin-rosiglitazone": "No",
  "metformin-pioglitazone": "No",
  "change": "Ch",
  "diabetesMed": "Yes",
  "diag_1": "250.8",
  "diag_2": "401",
  "diag_3": "428"
}
```

* **Response (200 OK - `PredictionResponse`)**:
```json
{
  "patient_id": "9f4b7a12-881c-4e89-99bf-81977752a12c",
  "risk_score": 0.684,
  "risk_tier": "high",
  "model_version": "Stacking_Classifier_v1.0",
  "inference_ms": 14.25
}
```

* **Risk Tiers Definition**:
  - `low`: Risk Score $< 0.35$ (Green)
  - `medium`: $0.35 \le$ Risk Score $\le 0.65$ (Amber)
  - `high`: Risk Score $> 0.65$ (Red)

---

### 💡 Explainable AI (XAI)

#### `GET /explain/{patient_id}`
Retrieves background-computed SHAP values, top risk factors, and LIME HTML explanations for a given prediction.

* **Responses**:
  * **202 Accepted** (Computation in progress):
    ```json
    {
      "status": "pending",
      "patient_id": "9f4b7a12-881c-4e89-99bf-81977752a12c"
    }
    ```
  * **200 OK** (Computation finished):
    ```json
    {
      "patient_id": "9f4b7a12-881c-4e89-99bf-81977752a12c",
      "shap_values": {
        "number_inpatient": 0.421,
        "time_in_hospital": 0.185,
        "num_medications": 0.092,
        "age_[60-70)": 0.045
      },
      "top_risk_factors": [
        "number_inpatient",
        "time_in_hospital",
        "num_medications"
      ],
      "base_value": 0.112,
      "lime_html": "<div>...LIME local explanation HTML iframe payload...</div>"
    }
    ```
  * **404 Not Found**: Patient ID not found in prediction cache.

---

### 📦 Batch Processing

#### `POST /predict/batch`
Processes multiple patient encounters via CSV/JSON payload for bulk hospital discharge reviews.

* **Response (200 OK)**:
```json
{
  "total_records": 50,
  "high_risk_count": 12,
  "medium_risk_count": 21,
  "low_risk_count": 17,
  "predictions": [
    {
      "row_index": 0,
      "patient_id": "batch_001",
      "risk_score": 0.78,
      "risk_tier": "high"
    }
  ]
}
```

---

## 3. Data Schemas (Pydantic Specifications)

```python
class PatientInput(BaseModel):
    race: str = Field(default="Caucasian")
    gender: str = Field(default="Female")
    age: str = Field(default="[60-70)")
    admission_type_id: int = Field(default=1)
    discharge_disposition_id: int = Field(default=1)
    admission_source_id: int = Field(default=7)
    time_in_hospital: int = Field(default=4)
    num_lab_procedures: int = Field(default=45)
    num_procedures: int = Field(default=1)
    num_medications: int = Field(default=15)
    number_outpatient: int = Field(default=0)
    number_emergency: int = Field(default=0)
    number_inpatient: int = Field(default=1)
    number_diagnoses: int = Field(default=7)
    # ... clinical med features ...
```
