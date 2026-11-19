"""Evaluate the fairness gate on the newest report and write the verdict.

    python -m scripts.check_fairness_gate            # current tolerances
    python -m scripts.check_fairness_gate --strict   # tighten to 0.10 / 0.05

Exit code 1 means the gate failed, so CI and the promotion step can stop.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

from src.evaluation.fairness_gate import evaluate_report_gate
from src.utils.config import BASE_DIR, PARAMS

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
GATE_PATH = os.path.join(REPORTS_DIR, "fairness_gate.json")


def latest_report_path() -> str:
    reports = glob.glob(os.path.join(REPORTS_DIR, "eval_*.json"))
    if not reports:
        msg = "No evaluation reports found; run `python -m scripts.run_evaluation` first."
        raise FileNotFoundError(msg)
    return max(reports, key=os.path.getmtime)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default=None, help="Report path (default: newest).")
    parser.add_argument("--model", default=None, help="Model name (default: served).")
    parser.add_argument("--strict", action="store_true", help="Tighten tolerances.")
    args = parser.parse_args()

    report_path = args.report or latest_report_path()
    with open(report_path, encoding="utf-8") as handle:
        report = json.load(handle)

    model = args.model
    if model is None:
        metadata_path = os.path.join(BASE_DIR, "models", "serving_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, encoding="utf-8") as handle:
                model = json.load(handle).get("model_name")
        model = model or next(iter(report.get("models", {})), None)
    if model is None:
        print("No model found in the report.", file=sys.stderr)
        return 2

    fairness = PARAMS.get("fairness", {})
    max_eo = 0.10 if args.strict else float(
        fairness.get("max_equal_opportunity_gap", 0.25),
    )
    max_cal = 0.05 if args.strict else float(fairness.get("max_calibration_gap", 0.10))

    result = evaluate_report_gate(
        report,
        model,
        max_eo_gap=max_eo,
        max_calibration_gap=max_cal,
    )
    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "report_path": os.path.relpath(report_path, BASE_DIR).replace("\\", "/"),
        "model": model,
        **result.as_dict(),
    }
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(GATE_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(json.dumps(payload, indent=2))
    print(f"Wrote {os.path.relpath(GATE_PATH, BASE_DIR)}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
