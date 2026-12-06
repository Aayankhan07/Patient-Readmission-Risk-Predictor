import json
import os
import warnings

# Add project root to sys.path so we can import api modules
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

MIN_SAMPLE_FOR_METRIC = 30

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from api.model_loader import ModelState  # noqa: E402


def calculate_group_metrics(df, group_mask, group_name, model_state):
    group_data = df[group_mask]
    n = len(group_data)

    if n == 0:
        return {
            "name": group_name,
            "sample_size": 0,
            "accuracy": 0.0,
            "roc_auc": 0.0,
            "selection_rate": 0.0,
            "metric_reliability": "not_computable",
            "warning": "No samples in this subgroup.",
        }

    X_group = group_data.drop(columns=["readmitted"])
    y_group = group_data["readmitted"]

    # 1. Run predictions directly using the underlying model object
    if model_state.model_type == "ann":
        preds_probs = model_state.model.predict(
            X_group.values.astype(np.float32),
            verbose=0,
        ).flatten()
    elif hasattr(model_state.model, "predict_proba"):
        preds_probs = model_state.model.predict_proba(X_group)
        if len(preds_probs.shape) > 1 and preds_probs.shape[1] > 1:
            preds_probs = preds_probs[:, 1]
        else:
            preds_probs = preds_probs.flatten()
    else:
        preds_probs = model_state.model.predict(X_group).flatten()

    preds_binary = (preds_probs >= 0.5).astype(int)

    # 2. Metrics
    accuracy = float(accuracy_score(y_group, preds_binary))

    # Compute ROC-AUC only if both classes are present in the subgroup slice
    if len(np.unique(y_group)) > 1:
        roc_auc = float(roc_auc_score(y_group, preds_probs))
    else:
        roc_auc = 0.5  # Neutral default for single-class subgroups

    selection_rate = float(np.mean(preds_binary))

    # 3. Reliability flag: small subgroups produce unstable metrics
    reliability: str
    warning_parts: list[str] = []
    if n < MIN_SAMPLE_FOR_METRIC:
        reliability = "low"
        warning_parts.append(
            f"Small sample (n={n}); metrics are statistically unstable and not suitable for audit conclusions."
        )
    else:
        reliability = "adequate"

    if len(np.unique(y_group)) < 2:
        warning_parts.append("Single-class subgroup; ROC-AUC set to neutral 0.5.")
        if reliability == "low":
            reliability = "low"

    return {
        "name": group_name,
        "sample_size": n,
        "accuracy": round(accuracy, 4),
        "roc_auc": round(roc_auc, 4),
        "selection_rate": round(selection_rate, 4),
        "metric_reliability": reliability,
        "warning": " ".join(warning_parts) if warning_parts else None,
    }


def analyze_fairness() -> None:

    # 1. Load active champion model state
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    model_state = ModelState()
    model_state.load()

    if not model_state.loaded:
        pass

    # 2. Load preprocessed test dataset
    test_path = "data/processed/test_processed.csv"
    if not os.path.exists(test_path):
        return

    df = pd.read_csv(test_path)

    # 3. Identify and construct subgroup masks based on scaled numerical flags
    race_masks = {}

    # Caucasian
    if "race_Caucasian" in df.columns:
        race_masks["Caucasian"] = df["race_Caucasian"] > 0

    # Asian
    if "race_Asian" in df.columns:
        race_masks["Asian"] = df["race_Asian"] > 0

    # Other
    if "race_Other" in df.columns:
        race_masks["Other"] = df["race_Other"] > 0

    # African American / Baseline Minority (corresponds to all one-hot columns being False)
    all_known_races = [col for col in df.columns if col.startswith("race_")]
    if all_known_races:
        race_masks["African American / Baseline"] = df[all_known_races].max(axis=1) < 0

    # Gender subgroups
    gender_masks = {}
    if "gender_Male" in df.columns:
        gender_masks["Male"] = df["gender_Male"] > 0
        gender_masks["Female"] = df["gender_Male"] < 0
    else:
        gender_masks["Male"] = pd.Series([True] * len(df))
        gender_masks["Female"] = pd.Series([False] * len(df))

    # 4. Compute metrics across subgroups
    fairness_results = {
        "race": [],
        "gender": [],
        "demographic_parity_ratio_race": {},
        "demographic_parity_ratio_gender": {},
    }

    for group_name, mask in race_masks.items():
        res = calculate_group_metrics(df, mask, group_name, model_state)
        fairness_results["race"].append(res)

    for group_name, mask in gender_masks.items():
        res = calculate_group_metrics(df, mask, group_name, model_state)
        fairness_results["gender"].append(res)

    # 5. Compute Demographic Parity Ratios
    # Only report ratios when the reference group has an adequate sample.
    ref_race_sr = 0.0
    ref_race_adequate = False
    for r in fairness_results["race"]:
        if r["name"] == "Caucasian" and r["sample_size"] >= MIN_SAMPLE_FOR_METRIC:
            ref_race_sr = r["selection_rate"] if r["selection_rate"] > 0 else 0.0
            ref_race_adequate = True

    if not ref_race_adequate:
        ref_race_sr = 0.0

    for r in fairness_results["race"]:
        if ref_race_sr > 0 and r["sample_size"] > 0:
            ratio = r["selection_rate"] / ref_race_sr
        else:
            ratio = 0.0
        fairness_results["demographic_parity_ratio_race"][r["name"]] = round(ratio, 4)

    # Gender Demographic Parity: Female vs Male selection rates comparison
    female_sr = 0.0
    male_sr = 0.0
    female_adequate = False
    male_adequate = False
    for g in fairness_results["gender"]:
        if g["name"] == "Female" and g["sample_size"] >= MIN_SAMPLE_FOR_METRIC:
            female_sr = g["selection_rate"] if g["selection_rate"] > 0 else 0.0
            female_adequate = True
        elif g["name"] == "Male" and g["sample_size"] >= MIN_SAMPLE_FOR_METRIC:
            male_sr = g["selection_rate"] if g["selection_rate"] > 0 else 0.0
            male_adequate = True

    if female_adequate and male_adequate and male_sr > 0:
        gender_ratio = female_sr / male_sr
    else:
        gender_ratio = 0.0

    fairness_results["demographic_parity_ratio_gender"] = {
        "Female_vs_Male": round(gender_ratio, 4),
    }

    # 6. Save results locally
    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "fairness_metrics.json")

    # 7. Emit a top-level note about overall sample size
    total_test_samples = len(df)
    fairness_results["_meta"] = {
        "total_test_samples": total_test_samples,
        "min_sample_for_reliable_metrics": MIN_SAMPLE_FOR_METRIC,
        "generated_by": "scripts/analyze_fairness.py",
        "caveat": (
            "Fairness metrics computed on the available test partition. "
            "Subgroups with sample_size below the reliability threshold have metric_reliability='low' "
            "and their accuracy/roc_auc/selection_rate should NOT be used as audit evidence. "
            "Demographic parity ratios are only meaningful when both comparison groups meet the threshold."
        ),
    }

    with open(output_path, "w") as f:
        json.dump(fairness_results, f, indent=4)

    print(f"Fairness metrics written to {output_path}")
    print(f"Total test samples analyzed: {total_test_samples}")
    print("\nSubgroup summary:")
    for grp in ["race", "gender"]:
        for r in fairness_results[grp]:
            warn = f"  [WARNING] {r['warning']}" if r.get("warning") else ""
            print(
                f"  {r['name']:40s} n={r['sample_size']:4d}  "
                f"acc={r['accuracy']:.3f}  auc={r['roc_auc']:.3f}  "
                f"sr={r['selection_rate']:.3f}  [{r['metric_reliability']}]"
                f"{warn}"
            )

    low_reliability = [
        r
        for grp in ["race", "gender"]
        for r in fairness_results[grp]
        if r.get("metric_reliability") == "low"
    ]
    if low_reliability:
        print("\n[WARNING] The following subgroups have low-reliability metrics due to small sample sizes:")
        for r in low_reliability:
            print(f"   - {r['name']} (n={r['sample_size']})")
        warnings.warn(
            "Fairness report contains low-reliability subgroup metrics. "
            "Recompute on a larger test set before drawing audit conclusions.",
            stacklevel=2,
        )


if __name__ == "__main__":
    analyze_fairness()
