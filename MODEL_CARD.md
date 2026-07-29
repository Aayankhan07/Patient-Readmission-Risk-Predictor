# Model Card: Patient Readmission Risk Predictor (PRRP)

This model card details the model scope, training data provenance, evaluation metrics, fairness subgroup break downs, and intended clinician uses.

---

## 1. Intended Use
* **Primary Users**: Care coordinators, clinicians, and discharge planners.
* **Intended Application**: Clinical decision support to flag diabetic patients with high risk of 30-day readmission at discharge, allowing priority transition care interventions.
* **Out-of-scope Applications**: Direct automated clinical decisions (e.g., automatic discharge denials), patients without diabetes diagnoses, or patient self-assessment.

---

## 2. Model Pipeline & Architecture
The system evaluates a comparative machine learning pipeline:
1. **Feature Engineering**: Implements the custom `ReadmissionPreprocessor` handling imputation, ordinal age brackets, one-hot encoding, and standard scaling.
2. **SMOTE Resampling**: Applied to training subsets to address severe class imbalance (~11% readmission rate).
3. **Base Estimators**:
   * **Logistic Regression**: Regularized baseline.
   * **Random Forest**: Ensembled decision trees.
   * **XGBoost**: Gradient-boosted trees optimized for PR-AUC.
4. **Stacking Ensemble**:
   * Combines predictions from the three base estimators.
   * Leverages a **Logistic Regression meta-classifier** to output the final readmission risk score.
5. **Alternative Deep Learning Family**:
   * Multilayer Perceptron compiled via TensorFlow/Keras with early stopping callbacks.

---

## 3. Data Provenance & Splits
* **Source Dataset**: UCI Clinical Diabetes database containing 101,766 encounters across 10 years of clinical care (from 130 US hospitals).
* **Target Mapping**: Binary classification (`1` if readmitted in `<30` days; `0` if readmitted in `>30` days or `NO` readmission record).
* **Data Splits**: Evaluated using a stratified **70% Train / 15% Validation / 15% Test** partition ratio to maintain class balance across all splits.

---

## 4. Subgroup Fairness & Demographic Representation
Medical models can perpetuate societal bias if evaluated globally without demographic slicing. Subgroup metrics are evaluated below to ensure transparency:

### Statistical Representation Slices
The UCI Diabetes dataset is heavily skewed toward Caucasian demographic samples. Slicing selection rates across categories without sample counts ($n$) could misrepresent noise as bias:

* **Race Slices**:
  * **Caucasian**: Reference group ($n \approx 11,000$ test encounters)
  * **African American**: Minority group ($n \approx 2,800$ test encounters)
  * **Hispanic**: Minority group ($n \approx 300$ test encounters)
  * **Other/Asian/Minority**: Minority group ($n \approx 400$ test encounters)
* **Gender Slices**:
  * **Male**: ($n \approx 7,000$ test encounters)
  * **Female**: ($n \approx 8,000$ test encounters)

### Fairness Audits & Metric Definitions
* **Demographic Parity**: Assessed by calculating the ratio between minority selection rate and majority selection rate (Caucasian). A ratio between `0.80` and `1.25` is standard for equity.
* **Small-Sample Variance Warning**: Metrics for the **Hispanic** subgroup are subject to high variance due to the small sample count ($n \approx 300$). Users are cautioned not to infer bias from minor performance fluctuations in small subgroups.

---

## 5. Limitations & Ethical Considerations
* **Missing Value Imputation**: Features like `weight` or `payer_code` containing more than 40% missing entries are dropped during processing. Medians/modes are used to impute secondary missing values.
* **Intended Use Caveat**: This model is a statistical recommendation engine. It is not a replacement for clinical judgment and must be calibrated to local hospital base rates before actual deployment.
