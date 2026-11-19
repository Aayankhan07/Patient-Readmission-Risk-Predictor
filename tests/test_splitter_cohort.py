"""Split and cohort tests: no patient leaks across splits; filters apply."""

import numpy as np
import pandas as pd
import pytest

from src.data.cohort import build_cohort
from src.data.splitter import split_data, split_report


def raw_frame(n_patients=60, encounters_per_patient=2, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    encounter_id = 100000
    for patient in range(n_patients):
        for _ in range(encounters_per_patient):
            encounter_id += 1
            rows.append(
                {
                    "encounter_id": encounter_id,
                    "patient_nbr": patient,
                    "race": rng.choice(["Caucasian", "AfricanAmerican", "Unknown"]),
                    "gender": rng.choice(["Male", "Female", "Unknown/Invalid"]),
                    "age": rng.choice(["[40-50)", "[60-70)", "[80-90)"]),
                    "weight": "?",
                    "medical_specialty": "?",
                    "discharge_disposition_id": rng.choice([1, 1, 1, 11, 19]),
                    "diag_1": rng.choice(["250.83", "428", "V57"]),
                    "diag_2": "428",
                    "diag_3": "276",
                    "readmitted": rng.choice(["<30", "<30", ">30", "NO"]),
                    "time_in_hospital": int(rng.integers(1, 10)),
                },
            )
    return pd.DataFrame(rows)


def test_cohort_excludes_hospice_and_death_discharges():
    raw = raw_frame()
    cohort, report = build_cohort(raw)
    assert not cohort["discharge_disposition_id"].isin([11, 19, 20, 21]).any()
    assert report.dropped_expired_discharge > 0
    assert report.final_rows < report.raw_rows


def test_cohort_drops_invalid_gender():
    raw = raw_frame()
    cohort, report = build_cohort(raw)
    assert "Unknown/Invalid" not in set(cohort["gender"])
    assert report.dropped_unknown_gender > 0


def test_cohort_groups_diagnosis_codes_into_chapters():
    raw = raw_frame()
    cohort, _report = build_cohort(raw)
    assert set(cohort["diag_1"]).issubset(
        {
            "Circulatory",
            "Diabetes",
            "Endocrine",
            "Supplementary",
            "Unclassified",
        },
    )
    # Grouping replaces the raw codes entirely.
    assert not any("." in str(value) for value in cohort["diag_1"])


def test_cohort_target_is_within_30_days():
    raw = raw_frame()
    cohort, _report = build_cohort(raw)
    assert set(cohort["readmitted"].unique()).issubset({0, 1})
    assert cohort["readmitted"].dtype.kind in "iu"


def test_split_keeps_patients_whole_and_disjoint():
    raw = raw_frame(n_patients=80)
    cohort, _report = build_cohort(raw)
    train, val, test = split_data(cohort)
    overlap = set(train["patient_nbr"]) & set(test["patient_nbr"])
    assert overlap == set()
    assert set(val["patient_nbr"]) & set(test["patient_nbr"]) == set()

    # No patient's encounters are split across two frames.
    for patient in set(test["patient_nbr"]):
        assert patient not in set(train["patient_nbr"])
        assert patient not in set(val["patient_nbr"])

    assert len(train) + len(val) + len(test) == len(cohort)


def test_split_report_reports_zero_overlap_and_sizes():
    raw = raw_frame(n_patients=80)
    cohort, _report = build_cohort(raw)
    train, val, test = split_data(cohort)
    report = split_report(train, val, test)
    assert report["leakage_free"] is True
    assert report["patient_overlap"]["train_test_patients"] == 0
    assert report["test"]["encounters"] == len(test)


def test_split_is_reproducible_with_the_same_seed():
    raw = raw_frame(n_patients=50)
    cohort, _report = build_cohort(raw)
    first = split_data(cohort)
    second = split_data(cohort)
    for left, right in zip(first, second, strict=True):
        assert list(left["encounter_id"]) == list(right["encounter_id"])


def test_cohort_requires_target_column():
    raw = raw_frame().drop(columns=["readmitted"])
    with pytest.raises(KeyError):
        build_cohort(raw)
