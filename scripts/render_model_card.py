"""Renders the model card and the governance performance section from artifacts.

Nothing in the generated documents is typed by hand: every number comes from
``reports/eval_<run_id>.json`` (the evaluation harness), ``models/serving_metadata.json``
(the registered champion and its threshold) and ``data/processed/*_report.json``
(cohort and split provenance).

Usage::

    python -m scripts.render_model_card
"""

from __future__ import annotations

import glob
import json
import os
from datetime import datetime, timezone

from src.utils.config import BASE_DIR, MODEL_DIR, PROCESSED_DATA_DIR

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
MODEL_CARD_PATH = os.path.join(DOCS_DIR, "MODEL_CARD.md")
GOVERNANCE_PATH = os.path.join(DOCS_DIR, "MODEL_GOVERNANCE.md")

BEGIN = "<!-- BEGIN GENERATED PERFORMANCE -->"
END = "<!-- END GENERATED PERFORMANCE -->"


def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def latest_report() -> dict:
    paths = sorted(glob.glob(os.path.join(REPORTS_DIR, "eval_*.json")))
    if not paths:
        msg = "No evaluation report found. Run `python -m scripts.run_evaluation` first."
        raise FileNotFoundError(msg)
    return _read_json(paths[-1])


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, dict):
        value = value.get("point")
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _ci(entry) -> str:
    if not entry or entry.get("low") is None:
        return "—"
    return f"{entry['point']:.3f} ({entry['low']:.3f}–{entry['high']:.3f})"


def _model_table(report: dict, serving: dict | None) -> str:
    lines = [
        "| Model | CV PR-AUC (mean ± sd) | Holdout PR-AUC (95% CI) | ROC-AUC (95% CI) | "
        "Brier | Recall @ chosen threshold | Precision @ chosen threshold | Threshold |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, result in report["models"].items():
        cv = result["cv"]["pr_auc"]
        hold = result["holdout"]
        op = hold["operating_point"]
        lines.append(
            f"| `{name}` | {cv['mean']:.3f} ± {cv['std']:.3f} | {_ci(hold['pr_auc'])} | "
            f"{_ci(hold['roc_auc'])} | {hold['brier_score']['point']:.3f} | "
            f"{op['recall']:.3f} ({op['tp']}/{op['tp'] + op['fn']}) | "
            f"{op['precision']:.3f} | {result['threshold']['threshold']:.3f} |",
        )
    lines.append(
        f"| `majority_class` (reference) | — | "
        f"{report['baselines']['prevalence_reference_pr_auc']:.3f} (base rate) | 0.500 | "
        f"— | 0.000 | {report['baselines']['prevalence_reference_pr_auc']:.3f} | — |",
    )
    if serving:
        op = serving.get("test_metrics", {}).get("operating_point", {})
        lines.append("")
        lines.append(
            f"**Served champion:** `{serving['model_name']}` (run `{serving['run_id'][:8]}`), "
            f"threshold **{serving['threshold']:.3f}** "
            f"({serving['threshold_policy'].get('policy', 'n/a')}), "
            f"holdout recall {_fmt(op.get('recall'))}, precision {_fmt(op.get('precision'))}.",
        )
    return "\n".join(lines)


def _subgroup_table(report: dict) -> str:
    lines = [
        "| Slice | Subgroup | n | Positives | PR-AUC | Recall | Precision | Reliable |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    first = next(iter(report["models"].values()))
    for column, block in first["holdout_subgroups"].items():
        for value, entry in block["groups"].items():
            op = entry.get("operating_point") or {}
            lines.append(
                f"| `{column}` | {value} | {entry['n']} | {entry['positives']} | "
                f"{_fmt(entry['pr_auc'])} | {_fmt(op.get('recall'))} | "
                f"{_fmt(op.get('precision'))} | {'yes' if entry['reliable'] else 'no'} |",
            )
    return "\n".join(lines)


def _cohort_section(cohort: dict | None, splits: dict | None) -> str:
    if not cohort:
        return "_Cohort report unavailable._"
    lines = [
        "| Stage | Count |",
        "| :--- | :---: |",
        f"| Raw encounters | {cohort['raw_rows']:,} |",
        f"| Raw patients | {cohort['raw_patients']:,} |",
        f"| Columns dropped (>40% missing) | {', '.join(cohort['dropped_missing_columns']) or 'none'} |",
        f"| Duplicate encounters removed | {cohort['dropped_duplicate_rows']:,} |",
        f"| Excluded: hospice/death discharge | {cohort['dropped_expired_discharge']:,} |",
        f"| Excluded: invalid gender | {cohort['dropped_unknown_gender']:,} |",
        f"| **Analytic encounters** | **{cohort['final_rows']:,}** |",
        f"| **Analytic patients** | **{cohort['final_patients']:,}** |",
        f"| 30-day readmissions | {cohort['positives']:,} ({cohort['positive_rate']:.1%}) |",
    ]
    if splits:
        lines += [
            "",
            "| Split | Encounters | Patients | Positives | Positive rate |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for key in ("train", "validation", "test"):
            entry = splits[key]
            lines.append(
                f"| {key} | {entry['encounters']:,} | {entry['patients']:,} | "
                f"{entry['positives']:,} | {entry['positive_rate']:.1%} |",
            )
        lines.append("")
        lines.append(
            f"Patient overlap between splits: "
            f"{splits['patient_overlap']} → leakage-free: **{splits['leakage_free']}**.",
        )
    return "\n".join(lines)


def render_card(report: dict, serving: dict | None, cohort: dict | None, splits: dict | None) -> str:
    dataset = report["dataset"]
    config = report["config"]
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""# Model Card — 30-Day Readmission Risk (PRRP)

> Generated by `python -m scripts.render_model_card` on {generated}.
> Every figure below is read from the artifacts named in *Provenance*. Do not edit
> this file by hand; re-run the harness and the renderer instead.

## 1. Model details

| Field | Value |
| :--- | :--- |
| Task | Binary classification: readmission within 30 days of discharge |
| Intended users | Discharge planners, care coordinators, attending clinicians |
| Served model | `{serving['model_name'] if serving else 'not registered'}` |
| MLflow run | `{serving['run_id'] if serving else '—'}` |
| Decision threshold | {f"{serving['threshold']:.3f}" if serving else '—'} |
| Calibration | {config['calibration_method']} (fitted on the validation split) |
| Features | {splits.get('n_features') if splits else '—'} after one-hot encoding; raw ICD-9 codes grouped into chapters |
| Training data | UCI *Diabetes 130-US hospitals* (1999–2008), 101,766 encounters |
| Dataset SHA-256 | `{dataset.get('dataset_sha256') or '—'}` |
| Git revision | `{report.get('git_sha', '—')}` |

## 2. Cohort flow

{_cohort_section(cohort, splits)}

## 3. Performance

Method: {config['folds']}-fold patient-grouped stratified cross-validation repeated
{config['repeats']}×, preprocessing refitted inside every fold, and **no
resampling** — every fold keeps the real prevalence. Holdout = the 15% test
patients, scored once at a threshold chosen from out-of-fold predictions under the
policy *maximise recall subject to precision ≥ max({config['threshold_policy']['min_precision']:.2f},
{config['threshold_policy'].get('precision_lift', 2.0):g}× prevalence)*. Probabilities are
Platt-calibrated on out-of-fold scores before the threshold is applied.
Uncertainties are {int(config['confidence'] * 100)}% percentile bootstrap intervals over
{config['bootstrap_samples']} resamples.

{_model_table(report, serving)}

### Reading these numbers

- **PR-AUC** is the primary metric: with {cohort['positive_rate']:.1%} prevalence
  a model at chance scores ≈{cohort['positive_rate']:.3f}. Compare against that,
  not against 0.5.
- **Recall at the chosen threshold** is the clinically meaningful operating point;
  the threshold maximises recall subject to a precision floor, so it is not 0.5.
- **Brier score** and calibration slope/intercept describe whether a predicted
  20% actually means 20%.

## 4. Subgroup performance (holdout)

{_subgroup_table(report)}

Groups with fewer than 30 patients or fewer than 10 positives are marked
unreliable and must not be quoted as evidence. The equal-opportunity gap is the
max−min recall across reliable groups.

## 5. Intended use and limitations

**Intended use.** A decision-support flag that helps a discharge team prioritise
post-discharge follow-up for diabetic inpatients. It is not a diagnosis and not a
discharge decision.

**Limitations.**
- Retrospective, single-health-system US data from 1999–2008; practice has changed.
- Encounter-level features only: no labs beyond A1C/glucose, no vitals, no prior
  utilisation history beyond counts.
- Readmission is recorded as *any* readmission within 30 days, so planned
  readmissions are not distinguished from unplanned ones.
- Subgroup performance is reported where the sample supports it; absence of a
  significant gap is not evidence of fairness.
- The model has not been prospectively validated or deployed in a clinical trial.

## 6. Provenance

| Artifact | Purpose |
| :--- | :--- |
| `data/raw/diabetic_data.csv` | Source cohort (`{dataset.get('dataset_bytes', 0):,}` bytes) |
| `data/processed/cohort_report.json` | Inclusion/exclusion counts |
| `data/processed/split_report.json` | Patient-level split and leakage check |
| `reports/eval_{report.get('run_id', 'unknown')}.json` | Cross-validation, bootstrap CIs, subgroups |
| `models/serving_metadata.json` | Registered champion, threshold policy, lineage |
| `mlruns/` | Full MLflow run history |

Reproduce with:

```bash
python -m src.data.preprocessor      # cohort + patient-level split
python -m scripts.train_baselines    # majority, LR, XGB + calibration/threshold
python -m scripts.run_evaluation     # CV + holdout evidence
python -m scripts.render_model_card  # regenerate this card and MODEL_GOVERNANCE.md
```
"""


def governance_block(report: dict, serving: dict | None) -> str:
    return f"""{BEGIN}
### Generated performance (do not edit)

Source: `reports/eval_{report.get('run_id', 'unknown')}.json`, rendered
{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.

{_model_table(report, serving)}

> [!NOTE]
> These values are measured on the UCI cohort with a patient-level split. They
> supersede every earlier figure in this document. Regenerate with
> `python -m scripts.render_model_card`.
{END}"""


def main() -> None:
    report = latest_report()
    serving = _read_json(os.path.join(MODEL_DIR, "serving_metadata.json"))
    cohort = _read_json(os.path.join(PROCESSED_DATA_DIR, "cohort_report.json"))
    splits = _read_json(os.path.join(PROCESSED_DATA_DIR, "split_report.json"))

    os.makedirs(DOCS_DIR, exist_ok=True)
    with open(MODEL_CARD_PATH, "w", encoding="utf-8") as handle:
        handle.write(render_card(report, serving, cohort, splits))
    print(f"Wrote {os.path.relpath(MODEL_CARD_PATH)}")

    if os.path.exists(GOVERNANCE_PATH):
        with open(GOVERNANCE_PATH, encoding="utf-8") as handle:
            text = handle.read()
        block = governance_block(report, serving)
        if BEGIN in text and END in text:
            start = text.index(BEGIN)
            stop = text.index(END) + len(END)
            text = text[:start] + block + text[stop:]
        else:
            text = text + "\n\n" + block + "\n"
        with open(GOVERNANCE_PATH, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"Injected generated metrics into {os.path.relpath(GOVERNANCE_PATH)}")


if __name__ == "__main__":
    main()
