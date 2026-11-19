import { test, expect } from "@playwright/test";

/**
 * Performance budget (P2b acceptance): score page LCP < 2.5 s.
 *
 * Measure against a production build, not the dev server:
 *   npm run build && PORT=3100 npm run start
 *   PRRP_WEB_URL=http://127.0.0.1:3100 PRRP_PERF=1 npx playwright test performance
 */
const BUDGET_MS = 2500;

test("score page renders its largest element inside the budget", async ({ page }) => {
  await page.goto("/score", { waitUntil: "load" });

  const lcp = await page.evaluate(
    () =>
      new Promise<number>((resolve) => {
        const nav = performance.getEntriesByType("largest-contentful-paint");
        if (nav.length > 0) {
          resolve((nav[nav.length - 1] as PerformanceEntry).startTime);
          return;
        }
        const observer = new PerformanceObserver((list) => {
          const entries = list.getEntries();
          observer.disconnect();
          resolve(entries[entries.length - 1].startTime);
        });
        observer.observe({ type: "largest-contentful-paint", buffered: true });
        setTimeout(() => resolve(-1), 8000);
      }),
  );

  console.log(`LCP on /score: ${lcp.toFixed(0)} ms (budget ${BUDGET_MS} ms)`);
  expect(lcp).toBeGreaterThan(0);

  if (process.env.PRRP_PERF === "1") {
    expect(lcp).toBeLessThan(BUDGET_MS);
  }
});
