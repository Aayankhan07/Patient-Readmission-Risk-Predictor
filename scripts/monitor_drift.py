"""Drift and outcome monitoring for the served model (P2 item 14).

Everything this job needs already exists in the audit store: each scored
encounter records the clinical inputs and the calibrated score under a hashed
reference, and ``POST /outcomes`` attaches the observed readmission.

It reports two things:

* **Input drift** — Population Stability Index per clinical feature, comparing
  the last ``window_days`` of scored patients with the training cohort. PSI is
  the standard "has the population moved" measure: < 0.10 stable, 0.10–0.25
  worth watching, > 0.25 material shift.
* **Outcome calibration** — predicted probability versus observed readmission
  rate for encounters whose outcome has been recorded. A model whose inputs
  drifted and whose observed rate no longer matches its predictions is the
  documented retraining trigger.

    python -m scripts.monitor_drift
    python -m scripts.monitor_drift --min-rows 10 --fail-on-alert
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from api.utils.audit import AUDIT_DB_PATH
from src.data.cohort import build_cohort
from src.data.loader import load_raw_data
from src.utils.config import BASE_DIR, PARAMS

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
DRIFT_FEATURES = (
    "age",
    "time_in_hospital",
    "num_procedures",
    "num_medications",
    "number_diagnoses",
    "A1Cresult",
    "insulin",
    "diabetesMed",
)
NUMERIC_FEATURES = ("time_in_hospital", "num_procedures", "num_medications", "number_diagnoses")


def _psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two samples of the same feature."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    """PSI for a categorical feature using category proportions."""
    ref = reference.astype(str).value_counts(normalize=True)
    cur = current.astype(str).value_counts(normalize=True)
    categories = sorted(set(ref.index) | set(cur.index))
    ref_pct = np.array([ref.get(c, 0.0) for c in categories], dtype=float) + 1e-6
    cur_pct = np.array([cur.get(c, 0.0) for c in categories], dtype=float) + 1e-6
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    from scipy.stats import ks_2samp

    return float(ks_2samp(reference, current).statistic)


def _reference_frame() -> pd.DataFrame:
    cohort, _report = build_cohort(load_raw_data())
    columns = [column for column in DRIFT_FEATURES if column in cohort.columns]
    return cohort[columns]


def _load_predictions(window_days: int) -> pd.DataFrame:
    """Reads recent prediction events and flattens the stored feature snapshot."""
    import sqlite3

    db_path = os.environ.get("AUDIT_DB_PATH", AUDIT_DB_PATH)
    if not os.path.exists(db_path):
        return pd.DataFrame()

    cutoff = (datetime.now(timezone.utc) - timedelta(days=window_days)).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT recorded_at, payload FROM audit_events
            WHERE action IN ('predict', 'predict_batch') AND recorded_at >= ?
            ORDER BY seq
            """,
            (cutoff,),
        ).fetchall()

    records = []
    for row in rows:
        payload = json.loads(row["payload"])
        features = payload.get("features") or {}
        if not features:
            continue
        records.append(
            {
                "recorded_at": row["recorded_at"],
                "risk_score": payload.get("risk_score"),
                **{key: features.get(key) for key in DRIFT_FEATURES},
            },
        )
    return pd.DataFrame(records)


def _load_outcomes() -> pd.DataFrame:
    import sqlite3

    db_path = os.environ.get("AUDIT_DB_PATH", AUDIT_DB_PATH)
    if not os.path.exists(db_path):
        return pd.DataFrame()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT patient_ref, readmitted_30d, recorded_at FROM outcome_events",
        ).fetchall()
    return pd.DataFrame([dict(row) for row in rows])


def _outcome_calibration(
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    min_joined: int = 30,
) -> dict:
    """Joins observed outcomes to stored scores, by hashed reference."""
    if predictions.empty or outcomes.empty:
        return {
            "joined": 0,
            "predicted_rate": None,
            "observed_rate": None,
            "gap": None,
            "actionable": False,
            "min_joined": min_joined,
        }

    import sqlite3

    db_path = os.environ.get("AUDIT_DB_PATH", AUDIT_DB_PATH)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT patient_ref, payload FROM audit_events
            WHERE action IN ('predict', 'predict_batch')
            """,
        ).fetchall()

    scores = {}
    for row in rows:
        payload = json.loads(row["payload"])
        if payload.get("risk_score") is not None:
            scores[row["patient_ref"]] = float(payload["risk_score"])

    joined = [
        (scores[row.patient_ref], int(row.readmitted_30d))
        for row in outcomes.itertuples()
        if row.patient_ref in scores
    ]
    if not joined:
        return {
            "joined": 0,
            "predicted_rate": None,
            "observed_rate": None,
            "gap": None,
            "actionable": False,
            "min_joined": min_joined,
        }

    predicted = float(np.mean([score for score, _ in joined]))
    observed = float(np.mean([label for _, label in joined]))
    return {
        "joined": len(joined),
        "predicted_rate": predicted,
        "observed_rate": observed,
        "gap": abs(predicted - observed),
        # One recorded outcome is not evidence that calibration has shifted.
        "actionable": bool(len(joined) >= min_joined),
        "min_joined": min_joined,
    }


def _send_alert(payload: dict) -> bool:
    webhook = os.environ.get("ALERT_WEBHOOK_URL")
    if not webhook:
        return False
    import requests

    try:
        requests.post(webhook, json=payload, timeout=5.0)
        return True
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-days", type=int, default=None)
    parser.add_argument("--min-rows", type=int, default=None)
    parser.add_argument("--fail-on-alert", action="store_true")
    args = parser.parse_args()

    config = PARAMS.get("monitoring", {})
    window_days = args.window_days or int(config.get("window_days", 30))
    min_rows = args.min_rows or int(config.get("min_rows_for_drift", 50))
    psi_warn = float(config.get("psi_warn", 0.10))
    psi_alert = float(config.get("psi_alert", 0.25))
    max_calibration_gap = float(config.get("max_calibration_gap", 0.05))

    predictions = _load_predictions(window_days)
    reference = _reference_frame()

    features: dict[str, dict] = {}
    if len(predictions) >= min_rows:
        for feature in DRIFT_FEATURES:
            if feature not in predictions or feature not in reference:
                continue
            current_values = predictions[feature].dropna()
            if current_values.empty:
                continue
            if feature in NUMERIC_FEATURES:
                ref_values = pd.to_numeric(reference[feature], errors="coerce").dropna()
                cur_values = pd.to_numeric(current_values, errors="coerce").dropna()
                psi = _psi(ref_values.to_numpy(), cur_values.to_numpy())
                ks = ks_statistic(ref_values.to_numpy(), cur_values.to_numpy())
            else:
                psi = _categorical_psi(reference[feature].dropna(), current_values)
                ks = None
            features[feature] = {
                "psi": round(psi, 4),
                "ks": round(ks, 4) if ks is not None else None,
                "status": "alert" if psi > psi_alert else ("warn" if psi > psi_warn else "ok"),
            }

    min_outcomes = int(config.get("min_outcomes_for_calibration", 30))
    calibration = _outcome_calibration(
        predictions,
        _load_outcomes(),
        min_joined=min_outcomes,
    )

    worst = max((entry["psi"] for entry in features.values()), default=None)
    alert = any(entry["status"] == "alert" for entry in features.values())
    warn = any(entry["status"] == "warn" for entry in features.values())
    calibration_failed = bool(
        calibration.get("actionable")
        and calibration["gap"] is not None
        and calibration["gap"] > max_calibration_gap
    )

    if len(predictions) < min_rows:
        status = "insufficient_data"
    elif alert or calibration_failed:
        status = "alert"
    elif warn:
        status = "warn"
    else:
        status = "ok"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_days": window_days,
        "rows_in_window": int(len(predictions)),
        "min_rows_for_drift": min_rows,
        "status": status,
        "max_psi": round(worst, 4) if worst is not None else None,
        "features": features,
        "outcome_calibration": calibration,
        "thresholds": {
            "psi_warn": psi_warn,
            "psi_alert": psi_alert,
            "max_calibration_gap": max_calibration_gap,
        },
        "retrain_recommended": bool(alert or calibration_failed),
        "notes": [
            "PSI compares scored-patient inputs with the analytic training cohort.",
            "Outcome calibration only counts encounters with a recorded outcome.",
            "Retrain when status is alert, then re-run the evaluation harness.",
        ],
    }

    os.makedirs(REPORTS_DIR, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(REPORTS_DIR, f"drift_{stamp}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    latest = os.path.join(REPORTS_DIR, "drift_latest.json")
    with open(latest, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    if status in {"alert", "warn"}:
        payload["alert_delivered"] = _send_alert(payload)

    print(json.dumps({k: payload[k] for k in ("status", "rows_in_window", "max_psi", "retrain_recommended", "outcome_calibration")}, indent=2))
    print(f"Wrote {os.path.relpath(path, BASE_DIR)}")
    return 1 if (args.fail_on_alert and status == "alert") else 0


if __name__ == "__main__":
    sys.exit(main())
