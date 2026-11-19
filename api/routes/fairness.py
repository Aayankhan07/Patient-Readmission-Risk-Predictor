"""Subgroup fairness evidence, served from the P0 evaluation report.

The Streamlit dashboard read a stale `data/fairness_metrics.json` produced on
the old 100-row sample (15 test rows). This endpoint reads the report written
by `python -m scripts.run_evaluation` instead, so the UI shows the same
numbers as `docs/MODEL_CARD.md`.
"""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from api.model_loader import model_state
from api.schemas.fairness import FairnessResponse, SliceSummary, SubgroupRow

router = APIRouter()

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "reports"

CAVEATS = [
    "Metrics are computed on the 15% holdout split of the UCI cohort, which is "
    "retrospective and drawn from a single US health system (1999-2008).",
    "A subgroup is marked unreliable below 30 patients or 10 positives; those "
    "rows must not be quoted as evidence.",
    "The equal-opportunity gap is max minus min recall across reliable groups. "
    "A gap is a finding to investigate, not a verdict on clinical use.",
    "Absence of a large gap on one slice is not evidence of fairness overall.",
]


def _latest_report() -> tuple[Path, dict]:
    """Returns the most recent evaluation report and its contents."""
    if not REPORTS_DIR.is_dir():
        raise HTTPException(
            status_code=503,
            detail="No evaluation reports found. Run `python -m scripts.run_evaluation`.",
        )
    reports = sorted(
        REPORTS_DIR.glob("eval_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not reports:
        raise HTTPException(
            status_code=503,
            detail="No evaluation reports found. Run `python -m scripts.run_evaluation`.",
        )
    path = reports[0]
    return path, json.loads(path.read_text(encoding="utf-8"))


def _metric(block: dict | None, key: str) -> float | None:
    """Reads a bootstrap metric block such as ``{"point": ..., "low": ...}``."""
    if not isinstance(block, dict):
        return None
    value = block.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _slice_summary(name: str, payload: dict) -> SliceSummary:
    groups = payload.get("groups", {}) or {}
    rows: list[SubgroupRow] = []
    for group_name, values in groups.items():
        operating_point = values.get("operating_point") or {}
        rows.append(
            SubgroupRow(
                slice=name,
                group=group_name,
                n=int(values.get("n", 0)),
                positives=int(values.get("positives", 0)),
                prevalence=values.get("prevalence"),
                pr_auc=_metric(values.get("pr_auc"), "point"),
                pr_auc_low=_metric(values.get("pr_auc"), "low"),
                pr_auc_high=_metric(values.get("pr_auc"), "high"),
                recall=operating_point.get("recall"),
                precision=operating_point.get("precision"),
                specificity=operating_point.get("specificity"),
                predicted_positive_rate=operating_point.get("predicted_positive_rate"),
                reliable=bool(values.get("reliable", False)),
            ),
        )

    rows.sort(key=lambda row: (-row.n, row.group))
    return SliceSummary(
        slice=name,
        equal_opportunity_gap=payload.get("equal_opportunity_gap"),
        reliable_groups=int(payload.get("reliable_groups", 0)),
        total_groups=len(rows),
        groups=rows,
    )


@router.get("/fairness", response_model=FairnessResponse)
def get_fairness() -> FairnessResponse:
    """Returns holdout subgroup metrics for the served model."""
    report_path, report = _latest_report()

    models = report.get("models", {}) or {}
    model_name = model_state.model_type if model_state.model_type in models else None
    if model_name is None:
        # Fall back to the model that the report itself evaluates first.
        model_name = next(iter(models), None)
    if model_name is None:
        raise HTTPException(status_code=503, detail="Report contains no model results.")

    model_report = models[model_name]
    holdout = model_report.get("holdout", {}) or {}
    subgroups = model_report.get("holdout_subgroups", {}) or {}

    dataset = report.get("dataset", {}) or {}
    return FairnessResponse(
        generated_at=report.get("generated_at"),
        report_path=str(report_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        model=model_name,
        run_id=report.get("run_id"),
        git_sha=report.get("git_sha"),
        dataset_sha256=dataset.get("dataset_sha256") if isinstance(dataset, dict) else None,
        holdout_n=holdout.get("n"),
        holdout_prevalence=holdout.get("prevalence"),
        slices=[_slice_summary(name, payload) for name, payload in subgroups.items()],
        caveats=CAVEATS,
    )
