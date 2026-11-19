import json
import os

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from src.data.cohort import (
    DIAGNOSIS_COLUMNS,
    TARGET_COL,
    build_cohort,
    group_diagnosis_code,
)
from src.utils.config import PARAMS, PREPROCESSOR_PATH


class ReadmissionPreprocessor(BaseEstimator, TransformerMixin):
    """Custom preprocessor class for the Patient Readmission Risk Predictor.
    Handles imputation, ordinal encoding of age, ICD-9 chapter grouping of
    diagnosis codes, one-hot encoding, and scaling.
    """

    def __init__(self) -> None:
        self.numeric_cols = []
        self.categorical_cols = []
        self.median_values = {}
        self.mode_values = {}
        self.scaler = StandardScaler()
        self.feature_columns_ = None
        self.numeric_features_ = []
        self.category_levels_ = {}
        self.age_mapping = {
            "[0-10)": 0,
            "[10-20)": 1,
            "[20-30)": 2,
            "[30-40)": 3,
            "[40-50)": 4,
            "[50-60)": 5,
            "[60-70)": 6,
            "[70-80)": 7,
            "[80-90)": 8,
            "[90-100)": 9,
        }

    def fit(self, X: pd.DataFrame, y=None):
        # A refit must rediscover the vocabulary and feature set.
        self.feature_columns_ = None
        X = X.copy()

        # Replace '?' with NaN
        X = X.replace("?", np.nan)
        X = self._group_diagnosis_columns(X)

        # Identify numeric and categorical columns
        self.numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        # Avoid treating target or ID columns in features if they exist
        for col in ["encounter_id", "patient_nbr", "readmitted"]:
            if col in self.numeric_cols:
                self.numeric_cols.remove(col)
            if col in self.categorical_cols:
                self.categorical_cols.remove(col)

        # Fit median and mode imputers
        for col in self.numeric_cols:
            self.median_values[col] = X[col].median()
            if pd.isna(self.median_values[col]):
                self.median_values[col] = 0.0

        for col in self.categorical_cols:
            if col == "age":
                continue
            self.mode_values[col] = (
                X[col].mode().iloc[0] if not X[col].mode().empty else "None"
            )

        # Transform temporarily to fit scaler
        X_trans = self._preprocess_except_scaling(X)

        # Keep every numeric column; drop one-hot columns that are (almost)
        # constant in training. A dummy true for 0.05% of encounters cannot be
        # learned, but it can dominate the score in a split where the category
        # happens to be absent, which is how a model ends up scoring 0.03 on one
        # split and 0.18 on another.
        min_support = float(
            PARAMS["data"].get("min_category_support", 0.001),
        )
        keep = []
        for column in X_trans.columns:
            support = float(X_trans[column].mean())
            # `age` is categorical in the raw frame but ordinal by the time it
            # reaches here, so it is a continuous feature for both purposes.
            is_numeric = column in self.numeric_cols or column == "age"
            if is_numeric or (min_support <= support <= 1.0 - min_support):
                keep.append(column)
        self.feature_columns_ = keep
        X_trans = X_trans[self.feature_columns_]

        # Scale ONLY the continuous/ordinal columns. Standardising one-hot dummies
        # divides by a near-zero standard deviation on rare categories (a drug
        # flag true for 0.1% of rows becomes a z-score of +/-50), which makes the
        # score distribution depend on how many rare rows land in each split.
        self.numeric_features_ = [
            c for c in self.numeric_cols if c in X_trans.columns
        ]
        if "age" in X_trans.columns:
            self.numeric_features_.append("age")
        self.scaler.fit(X_trans[self.numeric_features_])
        return self

    @staticmethod
    def _group_diagnosis_columns(X: pd.DataFrame) -> pd.DataFrame:
        """Maps raw ICD-9 codes to chapters. Idempotent for already-mapped values."""
        if not PARAMS["data"].get("group_diagnosis_codes", True):
            return X
        for col in DIAGNOSIS_COLUMNS:
            if col in X.columns:
                X[col] = X[col].map(group_diagnosis_code)
        return X

    def _preprocess_except_scaling(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X = X.replace("?", np.nan)
        X = self._group_diagnosis_columns(X)

        # Impute numeric
        for col in self.numeric_cols:
            if col not in X.columns:
                X[col] = self.median_values.get(col, 0.0)
            val = self.median_values.get(col, 0.0)
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(val)

        # Impute categorical
        for col in self.categorical_cols:
            if col == "age":
                continue
            if col not in X.columns:
                X[col] = self.mode_values.get(col, "None")
            val = self.mode_values.get(col, "None")
            X[col] = X[col].fillna(val)

        # Age Ordinal Encoding
        X["age"] = X["age"].fillna("[50-60)")  # default to middle bracket if NaN
        X["age"] = X["age"].map(lambda x: self.age_mapping.get(str(x), 5))

        # One-hot encoding for nominal categories.
        nominal_cols = [
            c for c in self.categorical_cols if c != "age" and c in X.columns
        ]
        if self.feature_columns_ is None:
            # Fit: learn the category vocabulary from the training rows.
            self.category_levels_ = {
                col: sorted(X[col].astype(str).unique().tolist())
                for col in nominal_cols
            }
            X_encoded = pd.get_dummies(X, columns=nominal_cols, drop_first=True)
        else:
            # Transform: build the dummies from the FITTED vocabulary. Letting
            # pandas rediscover categories per frame encodes a split where a
            # category is absent as "all zeros", which silently changes the
            # meaning of the reference level and shifts every score.
            numeric_block = X.drop(columns=nominal_cols)
            dummy_data = {}
            for col, levels in self.category_levels_.items():
                values = X[col].astype(str)
                for level in levels[1:]:
                    dummy_data[f"{col}_{level}"] = (values == level).astype(float)
            X_encoded = pd.concat(
                [numeric_block, pd.DataFrame(dummy_data, index=X.index)],
                axis=1,
            )

        # Ensure all columns exist as expected (handling unseen or missing categories at test/inference time)
        if self.feature_columns_ is not None:
            # Reindex with fitted feature columns, filling missing with 0 (since they are one-hot)
            # Only keep columns in feature_columns_
            missing_cols = set(self.feature_columns_) - set(X_encoded.columns)
            for c in missing_cols:
                X_encoded[c] = 0
            X_encoded = X_encoded[self.feature_columns_]

        # Drop ID features if they are still there
        for col in ["encounter_id", "patient_nbr", "readmitted"]:
            if col in X_encoded.columns:
                X_encoded = X_encoded.drop(columns=[col])

        return X_encoded

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_trans = self._preprocess_except_scaling(X)
        numeric_features = getattr(self, "numeric_features_", None)
        if numeric_features is None:
            # Backwards compatibility with preprocessors pickled before the fix.
            numeric_features = self.feature_columns_
        scaled = X_trans.copy()
        if numeric_features:
            scaled[numeric_features] = self.scaler.transform(X_trans[numeric_features])
        return scaled[self.feature_columns_]


def preprocess_raw_dataset(df: pd.DataFrame, with_report: bool = False):
    """Applies the cohort filters to a raw dataframe.

    Returns the cleaned frame, or ``(frame, report)`` when ``with_report`` is set.
    """
    cleaned, report = build_cohort(df)
    if with_report:
        return cleaned, report
    return cleaned


def apply_smote(X: pd.DataFrame, y: pd.Series):
    """Balances classes in the training set using SMOTE."""
    smote = SMOTE(random_state=int(PARAMS["data"]["random_state"]))
    X_res, y_res = smote.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)


def main() -> None:
    from src.data.loader import load_raw_data
    from src.data.splitter import split_data, split_report
    from src.utils.config import PROCESSED_DATA_DIR

    # 1. Load raw dataset and apply the documented cohort criteria
    df = load_raw_data()
    df_clean, cohort = preprocess_raw_dataset(df, with_report=True)

    # 2. Patient-level split (never row-level)
    df_train, df_val, df_test = split_data(df_clean)
    splits = split_report(df_train, df_val, df_test)
    if not splits["leakage_free"]:
        msg = f"Patient leakage detected across splits: {splits['patient_overlap']}"
        raise RuntimeError(msg)

    # Separate features and target
    X_train_raw = df_train.drop(columns=[TARGET_COL])
    y_train = df_train[TARGET_COL]
    X_val_raw = df_val.drop(columns=[TARGET_COL])
    y_val = df_val[TARGET_COL]
    X_test_raw = df_test.drop(columns=[TARGET_COL])
    y_test = df_test[TARGET_COL]

    # 3. Fit preprocessor on the training patients only
    preprocessor = ReadmissionPreprocessor()
    preprocessor.fit(X_train_raw)

    X_train_scaled = preprocessor.transform(X_train_raw)
    X_val_scaled = preprocessor.transform(X_val_raw)
    X_test_scaled = preprocessor.transform(X_test_raw)

    os.makedirs(os.path.dirname(PREPROCESSOR_PATH), exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    # 4. Persist the processed splits.
    # The training split keeps its natural 11% prevalence: resampling distorts
    # the probability scale, and the imbalance is handled by the model's own
    # class weighting plus the calibrator fitted on validation. SMOTE remains
    # available via `apply_smote` for comparison studies.
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    X_train_scaled.assign(**{TARGET_COL: y_train.values}).to_csv(
        os.path.join(PROCESSED_DATA_DIR, "train_processed.csv"),
        index=False,
    )
    X_val_scaled.assign(**{TARGET_COL: y_val.values}).to_csv(
        os.path.join(PROCESSED_DATA_DIR, "val_processed.csv"),
        index=False,
    )
    X_test_scaled.assign(**{TARGET_COL: y_test.values}).to_csv(
        os.path.join(PROCESSED_DATA_DIR, "test_processed.csv"),
        index=False,
    )

    # 6. Write the cohort flow and split provenance for the model card
    with open(
        os.path.join(PROCESSED_DATA_DIR, "cohort_report.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(cohort.as_dict(), handle, indent=2)
    with open(
        os.path.join(PROCESSED_DATA_DIR, "split_report.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {**splits, "n_features": len(preprocessor.feature_columns_)},
            handle,
            indent=2,
        )

    print(
        "Prepared cohort: "
        f"{cohort.final_rows} encounters / {cohort.final_patients} patients "
        f"(+{cohort.positive_rate:.1%} 30-day readmissions), "
        f"{len(preprocessor.feature_columns_)} features"
    )
    print(
        "Splits: "
        f"train {splits['train']['encounters']} enc / {splits['train']['patients']} pts, "
        f"val {splits['validation']['encounters']} / {splits['validation']['patients']}, "
        f"test {splits['test']['encounters']} / {splits['test']['patients']} "
        f"(leakage_free={splits['leakage_free']})"
    )


if __name__ == "__main__":
    # Load the module a second time under its package name. Running `python -m`
    # makes this file `__main__`, and anything pickled from here would record the
    # class as `__main__.ReadmissionPreprocessor`, which cannot be unpickled by
    # the API or by pytest. Delegating to the imported module keeps the pickled
    # class importable as `src.data.preprocessor.ReadmissionPreprocessor`.
    from src.data import preprocessor as _preprocessor_module

    _preprocessor_module.main()
