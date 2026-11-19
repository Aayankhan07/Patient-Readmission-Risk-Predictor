"""Patient-level dataset splitting.

The UCI dataset contains repeat encounters for the same patient. Splitting rows
puts the same patient on both sides of the train/test boundary and inflates every
downstream metric, so all splits here are made at the ``patient_nbr`` level.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.utils.config import PARAMS


def split_data(
    df: pd.DataFrame,
    target_col: str = "readmitted",
    group_col: str | None = None,
):
    """Splits the dataframe into train/validation/test sets with disjoint patients.

    Ratios come from ``params.yaml`` (85/15 train/test, then 15/85 of the
    remainder for validation), i.e. 70/15/15 of the encounters.
    """
    test_size = float(PARAMS["data"]["test_size"])
    val_size = float(PARAMS["data"]["val_size"])
    random_state = int(PARAMS["data"]["random_state"])
    group_col = group_col or PARAMS["data"].get("group_column", "patient_nbr")

    if group_col not in df.columns:
        msg = f"Group column '{group_col}' is required for a patient-level split"
        raise KeyError(msg)

    groups = df[group_col]
    if groups.nunique() < 3:
        msg = "Need at least three distinct patients to build three disjoint splits"
        raise ValueError(msg)

    # Stage 1: hold out the test patients.
    outer = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_val_idx, test_idx = next(outer.split(df, groups=groups))

    df_train_val = df.iloc[train_val_idx]
    df_test = df.iloc[test_idx]

    # Stage 2: carve validation patients out of the remaining patients.
    relative_val_size = val_size / (1.0 - test_size)
    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_val_size,
        random_state=random_state + 1,
    )
    train_idx, val_idx = next(
        inner.split(df_train_val, groups=df_train_val[group_col]),
    )

    return (
        df_train_val.iloc[train_idx].reset_index(drop=True),
        df_train_val.iloc[val_idx].reset_index(drop=True),
        df_test.reset_index(drop=True),
    )


def split_report(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    target_col: str = "readmitted",
    group_col: str | None = None,
) -> dict:
    """Summarises each split and proves that no patient appears twice."""
    group_col = group_col or PARAMS["data"].get("group_column", "patient_nbr")

    train_groups = set(df_train[group_col])
    val_groups = set(df_val[group_col])
    test_groups = set(df_test[group_col])

    overlaps = {
        "train_val_patients": len(train_groups & val_groups),
        "train_test_patients": len(train_groups & test_groups),
        "val_test_patients": len(val_groups & test_groups),
    }

    def _summary(frame: pd.DataFrame) -> dict:
        positives = int(frame[target_col].sum())
        return {
            "encounters": int(len(frame)),
            "patients": int(frame[group_col].nunique()),
            "positives": positives,
            "positive_rate": round(positives / len(frame), 6) if len(frame) else 0.0,
        }

    return {
        "group_column": group_col,
        "train": _summary(df_train),
        "validation": _summary(df_val),
        "test": _summary(df_test),
        "patient_overlap": overlaps,
        "leakage_free": all(value == 0 for value in overlaps.values()),
    }
