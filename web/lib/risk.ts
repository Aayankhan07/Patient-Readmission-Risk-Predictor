/**
 * The one place risk bands, tier wording and clinical framing live.
 *
 * The API decides the tier (`GET /predict` -> `risk_tier`); this module only
 * describes how that tier is presented. It must stay in sync with
 * `dashboard/styles.py` and `api/routes/predict.py` while Streamlit runs in
 * parallel, and becomes the only copy once the cutover happens.
 */

export type RiskTier = "low" | "medium" | "high";

/** Predicted readmission probability bands, in percent. */
export const RISK_BANDS = {
  lowMaxPercent: 35,
  highMinPercent: 65,
} as const;

export const TIER_LABELS: Record<RiskTier, string> = {
  low: "Low risk",
  medium: "Medium risk",
  high: "High risk",
};

export const TIER_HEX: Record<RiskTier, string> = {
  low: "#2A9D8F",
  medium: "#D4A24E",
  high: "#E76F51",
};

export const TIER_RANGES: Record<RiskTier, string> = {
  low: `below ${RISK_BANDS.lowMaxPercent}%`,
  medium: `${RISK_BANDS.lowMaxPercent}% to ${RISK_BANDS.highMinPercent}%`,
  high: `above ${RISK_BANDS.highMinPercent}%`,
};

/** Narrows an API string to a known tier without trusting the payload. */
export function asRiskTier(value: string): RiskTier | null {
  return value === "low" || value === "medium" || value === "high" ? value : null;
}

export const ASSISTIVE_NOTE =
  "This tool supports clinical judgment; it does not replace it. Read the " +
  "result alongside the full patient chart and your own assessment. Risk " +
  "bands are tool thresholds, not clinical orders.";

export const SAMPLE_INPUT_NOTE =
  "Default values are a sample profile. Replace them with the patient in " +
  "front of you.";

export const THRESHOLD_NOTE =
  "The operating point is not 0.5: it is chosen on validation predictions to " +
  "maximise recall subject to a precision floor, then stored with the model.";

export function formatPercent(score: number, digits = 1): string {
  return `${(score * 100).toFixed(digits)}%`;
}

export function formatPoints(delta: number): string {
  const points = delta * 100;
  const sign = points > 0 ? "+" : "";
  return `${sign}${points.toFixed(1)} pts`;
}
