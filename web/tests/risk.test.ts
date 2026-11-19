import { describe, expect, it } from "vitest";

import {
  RISK_BANDS,
  TIER_LABELS,
  TIER_RANGES,
  asRiskTier,
  formatPercent,
  formatPoints,
} from "@/lib/risk";

describe("risk presentation", () => {
  it("keeps the documented bands", () => {
    expect(RISK_BANDS.lowMaxPercent).toBe(35);
    expect(RISK_BANDS.highMinPercent).toBe(65);
    expect(TIER_RANGES.medium).toBe("35% to 65%");
  });

  it("labels every known tier", () => {
    expect(TIER_LABELS.low).toBe("Low risk");
    expect(TIER_LABELS.medium).toBe("Medium risk");
    expect(TIER_LABELS.high).toBe("High risk");
  });

  it("rejects tier strings the API should never send", () => {
    expect(asRiskTier("low")).toBe("low");
    expect(asRiskTier("HIGH")).toBeNull();
    expect(asRiskTier("")).toBeNull();
  });

  it("formats probabilities and deltas", () => {
    expect(formatPercent(0.1384)).toBe("13.8%");
    expect(formatPercent(0.5, 0)).toBe("50%");
    expect(formatPoints(0.0123)).toBe("+1.2 pts");
    expect(formatPoints(-0.0521)).toBe("-5.2 pts");
  });
});
