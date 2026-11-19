"""Typed contract for the subgroup fairness evidence endpoint.

The numbers come from the P0 evaluation report (`reports/eval_<run_id>.json`),
not from a separate ad-hoc analysis, so the page and the model card cannot
disagree.
"""

from pydantic import BaseModel


class SubgroupRow(BaseModel):
    slice: str
    group: str
    n: int
    positives: int
    prevalence: float | None = None
    pr_auc: float | None = None
    pr_auc_low: float | None = None
    pr_auc_high: float | None = None
    recall: float | None = None
    precision: float | None = None
    specificity: float | None = None
    predicted_positive_rate: float | None = None
    reliable: bool


class SliceSummary(BaseModel):
    slice: str
    equal_opportunity_gap: float | None = None
    reliable_groups: int
    total_groups: int
    groups: list[SubgroupRow]


class FairnessResponse(BaseModel):
    generated_at: str | None = None
    report_path: str
    model: str
    run_id: str | None = None
    git_sha: str | None = None
    dataset_sha256: str | None = None
    holdout_n: int | None = None
    holdout_prevalence: float | None = None
    slices: list[SliceSummary]
    caveats: list[str]
