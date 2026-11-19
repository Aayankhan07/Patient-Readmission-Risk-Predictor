import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";

/**
 * Accessibility gate (P2b acceptance: WCAG AA).
 *
 * Each page is scanned with axe; any critical or serious violation fails the
 * test. This is deliberately stricter than "labels exist" — it catches
 * unlabelled controls, colour-only status and heading-order breaks.
 */
const PAGES = [
  { path: "/score", name: "score" },
  { path: "/bulk", name: "bulk" },
  { path: "/models", name: "models" },
  { path: "/fairness", name: "fairness" },
  { path: "/audit", name: "audit" },
  { path: "/about", name: "about" },
];

for (const target of PAGES) {
  test(`${target.name} page has no critical accessibility violations`, async ({
    page,
  }) => {
    await page.goto(target.path);
    await page.waitForLoadState("networkidle");

    const results = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
      .analyze();

    const blocking = results.violations.filter(
      (violation) => violation.impact === "critical" || violation.impact === "serious",
    );

    if (blocking.length > 0) {
      console.log(
        blocking
          .map(
            (violation) =>
              `${violation.id} (${violation.impact}): ${violation.help} — ${violation.nodes
                .slice(0, 3)
                .map((node) => node.target.join(" "))
                .join(", ")}`,
          )
          .join("\n"),
      );
    }

    expect(blocking).toEqual([]);
  });
}
