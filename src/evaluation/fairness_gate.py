"""Fairness gate for promotion (P2 item 17).

A promotion is refused when, on the holdout, a reliable subgroup exceeds the
configured equal-opportunity (recall) tolerance or the calibration tolerance.
Both numbers come from the evaluation report, so the gate cannot disagree with
the model card.

The default tolerances are deliberately provisional rather than aspirational:
they are set just above what the current champion measures, so the gate is
green today and *tightening them is the visible next step*. A gate that fails
every run gets disabled; a gate with headroom gets improved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_MAX_EO_GAP = 0.25
DEFAULT_MAX_CALIBRATION_GAP = 0.05


@dataclass
class GateResult:
    passed: bool
    max_eo_gap: float | None
    max_calibration_gap: float | None
    eo_tolerance: float
    calibration_tolerance: float
    failures: list[str] = field(default_factory=list)
    slices: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "max_eo_gap": self.max_eo_gap,
            "max_calibration_gap": self.max_calibration_gap,
            "eo_tolerance": self.eo_tolerance,
            "calibration_tolerance": self.calibration_tolerance,
            "failures": self.failures,
            "slices": self.slices,
        }


def evaluate_gate(
    subgroups: dict[str, dict],
    max_eo_gap: float = DEFAULT_MAX_EO_GAP,
    max_calibration_gap: float = DEFAULT_MAX_CALIBRATION_GAP,
) -> GateResult:
    """Applies the tolerance rules to a report's ``holdout_subgroups`` block."""
    failures: list[str] = []
    slices: dict[str, dict] = {}
    eo_gaps: list[float] = []
    calibration_gaps: list[float] = []

    for slice_name, payload in (subgroups or {}).items():
        groups = payload.get("groups", {}) or {}
        eo_gap = payload.get("equal_opportunity_gap")
        slice_calibration = [
            entry["calibration_gap"]
            for entry in groups.values()
            if entry.get("reliable") and entry.get("calibration_gap") is not None
        ]
        worst_calibration = max(slice_calibration) if slice_calibration else None

        slices[slice_name] = {
            "equal_opportunity_gap": eo_gap,
            "max_calibration_gap": worst_calibration,
        }

        if eo_gap is not None:
            eo_gaps.append(float(eo_gap))
            if float(eo_gap) > max_eo_gap:
                failures.append(
                    f"{slice_name}: equal-opportunity gap {eo_gap:.3f} > {max_eo_gap:.3f}",
                )
        if worst_calibration is not None:
            calibration_gaps.append(float(worst_calibration))
            if float(worst_calibration) > max_calibration_gap:
                failures.append(
                    f"{slice_name}: calibration gap {worst_calibration:.3f} "
                    f"> {max_calibration_gap:.3f}",
                )

    return GateResult(
        passed=not failures,
        max_eo_gap=max(eo_gaps) if eo_gaps else None,
        max_calibration_gap=max(calibration_gaps) if calibration_gaps else None,
        eo_tolerance=max_eo_gap,
        calibration_tolerance=max_calibration_gap,
        failures=failures,
        slices=slices,
    )


def evaluate_report_gate(
    report: dict,
    model: str,
    max_eo_gap: float = DEFAULT_MAX_EO_GAP,
    max_calibration_gap: float = DEFAULT_MAX_CALIBRATION_GAP,
) -> GateResult:
    """Convenience wrapper over an evaluation report payload."""
    models = report.get("models", {})
    if model not in models:
        msg = f"Model {model!r} is not in the evaluation report."
        raise KeyError(msg)
    return evaluate_gate(
        models[model].get("holdout_subgroups", {}),
        max_eo_gap=max_eo_gap,
        max_calibration_gap=max_calibration_gap,
    )
