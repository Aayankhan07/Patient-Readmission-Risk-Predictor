import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { RiskCard } from "@/components/risk-card";

describe("RiskCard", () => {
  it("renders the probability, tier and threshold from the API response", () => {
    render(
      <RiskCard
        score={0.285}
        tier="medium"
        inferenceMs={12.34}
        threshold={0.138}
        calibrated
      />,
    );

    expect(screen.getByText("28.5%")).toBeInTheDocument();
    expect(screen.getByText("Medium risk")).toBeInTheDocument();
    expect(screen.getByText("0.138")).toBeInTheDocument();
    expect(screen.getByText("12.3 ms")).toBeInTheDocument();
    expect(screen.getByText(/Platt-calibrated/)).toBeInTheDocument();
  });

  it("falls back to neutral wording for an unknown tier", () => {
    render(<RiskCard score={0.1} tier="unexpected" inferenceMs={1} />);
    expect(screen.getByText("unexpected risk")).toBeInTheDocument();
  });
});
