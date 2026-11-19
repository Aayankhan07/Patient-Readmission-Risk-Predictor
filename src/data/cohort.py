"""Cohort construction for the UCI *Diabetes 130-US hospitals* dataset.

Everything that decides *which encounters are in scope* lives here so that the
training pipeline, the evaluation harness and the documentation all describe the
same population. The report produced by :func:`build_cohort` is the CONSORT-style
cohort flow quoted in the model card.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.utils.config import PARAMS

TARGET_COL = "readmitted"
GROUP_COL = "patient_nbr"
ID_COLUMNS = ("encounter_id", "patient_nbr")

# ICD-9 chapter labels. Nine of these cover >95% of encounters; the rest are
# retained so that rare chapters are not silently merged into the majority.
ICD9_CHAPTERS: tuple[tuple[float, float, str], ...] = (
    (1, 139, "Infectious"),
    (140, 239, "Neoplasms"),
    (240, 249, "Endocrine"),
    (250, 250, "Diabetes"),
    (251, 279, "Endocrine"),
    (280, 289, "Blood"),
    (290, 319, "Mental"),
    (320, 389, "Nervous"),
    (390, 459, "Circulatory"),
    (460, 519, "Respiratory"),
    (520, 579, "Digestive"),
    (580, 629, "Genitourinary"),
    (630, 679, "Pregnancy"),
    (680, 709, "Skin"),
    (710, 739, "Musculoskeletal"),
    (740, 759, "Congenital"),
    (760, 779, "Perinatal"),
    (780, 799, "Symptoms"),
    (800, 999, "Injury"),
)

DIAGNOSIS_COLUMNS = ("diag_1", "diag_2", "diag_3")


def group_diagnosis_code(value: object) -> str:
    """Maps a raw ICD-9 code (``"428"``, ``"250.83"``, ``"V45.7"``) to a chapter.

    Unparseable or missing codes map to ``"Unclassified"`` rather than raising,
    so that a single malformed row cannot break inference.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Unclassified"

    text = str(value).strip()
    if not text or text in {"?", "nan", "None", "Unknown"}:
        return "Unclassified"

    try:
        code = float(text.split()[0])
    except ValueError:
        # V-codes and E-codes are supplementary classifications in ICD-9.
        if text[0].upper() in {"V", "E"}:
            return "Supplementary"
        return "Unclassified"

    for low, high, label in ICD9_CHAPTERS:
        if low <= code <= high:
            return label
    return "Unclassified"


@dataclass
class CohortReport:
    """Encounter- and patient-level counts for every cohort filter applied."""

    raw_rows: int = 0
    raw_patients: int = 0
    dropped_missing_columns: list[str] = field(default_factory=list)
    dropped_high_missing_rows: int = 0
    dropped_duplicate_rows: int = 0
    dropped_expired_discharge: int = 0
    dropped_unknown_gender: int = 0
    final_rows: int = 0
    final_patients: int = 0
    positives: int = 0
    positive_rate: float = 0.0

    def as_dict(self) -> dict:
        return {
            "raw_rows": self.raw_rows,
            "raw_patients": self.raw_patients,
            "dropped_missing_columns": self.dropped_missing_columns,
            "dropped_high_missing_rows": self.dropped_high_missing_rows,
            "dropped_duplicate_rows": self.dropped_duplicate_rows,
            "dropped_expired_discharge": self.dropped_expired_discharge,
            "dropped_unknown_gender": self.dropped_unknown_gender,
            "final_rows": self.final_rows,
            "final_patients": self.final_patients,
            "positives": self.positives,
            "positive_rate": round(self.positive_rate, 6),
            "filters": {
                "exclude_discharge_disposition_ids": PARAMS["data"][
                    "exclude_discharge_disposition_ids"
                ],
                "exclude_gender": PARAMS["data"]["exclude_gender"],
                "max_missing_fraction": PARAMS["data"]["max_missing_fraction"],
            },
        }


def _map_target(series: pd.Series) -> pd.Series:
    return series.apply(lambda x: 1 if str(x).strip() == "<30" else 0).astype(int)


def build_cohort(df: pd.DataFrame) -> tuple[pd.DataFrame, CohortReport]:
    """Applies the documented inclusion/exclusion criteria.

    Order matters and is recorded in the report:

    1. ``?`` sentinels become NaN.
    2. Columns with more than ``max_missing_fraction`` missing values are dropped
       (``weight`` and ``payer_code`` on the real cohort).
    3. Exact duplicate encounters are removed.
    4. ``readmitted`` is binarised to 30-day readmission.
    5. Encounters discharged to hospice or that died are excluded — they cannot
       be readmitted, so including them biases every metric downward.
    6. Encounters with an invalid recorded gender are excluded.
    """
    report = CohortReport(raw_rows=int(len(df)), raw_patients=int(df[GROUP_COL].nunique()))

    work = df.replace("?", np.nan).copy()

    max_missing = float(PARAMS["data"]["max_missing_fraction"])
    missing_pct = work.isnull().mean()
    to_drop = sorted(missing_pct[missing_pct > max_missing].index.tolist())
    report.dropped_missing_columns = to_drop
    work = work.drop(columns=to_drop)

    before = len(work)
    work = work.drop_duplicates()
    report.dropped_duplicate_rows = int(before - len(work))

    if TARGET_COL not in work.columns:
        msg = f"Target column '{TARGET_COL}' missing from the raw dataset"
        raise KeyError(msg)
    work[TARGET_COL] = _map_target(work[TARGET_COL])

    excluded_ids = PARAMS["data"]["exclude_discharge_disposition_ids"]
    before = len(work)
    work = work[~work["discharge_disposition_id"].isin(excluded_ids)]
    report.dropped_expired_discharge = int(before - len(work))

    excluded_gender = [g.lower() for g in PARAMS["data"]["exclude_gender"]]
    before = len(work)
    work = work[~work["gender"].astype(str).str.lower().isin(excluded_gender)]
    report.dropped_unknown_gender = int(before - len(work))

    if PARAMS["data"].get("group_diagnosis_codes", True):
        for column in DIAGNOSIS_COLUMNS:
            if column in work.columns:
                work[column] = work[column].map(group_diagnosis_code)

    report.final_rows = int(len(work))
    report.final_patients = int(work[GROUP_COL].nunique())
    report.positives = int(work[TARGET_COL].sum())
    report.positive_rate = (
        float(report.positives) / report.final_rows if report.final_rows else 0.0
    )
    return work.reset_index(drop=True), report
