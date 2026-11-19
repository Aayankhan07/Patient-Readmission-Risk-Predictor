import { test, expect } from "@playwright/test";

const HEADER = [
  "age",
  "time_in_hospital",
  "num_procedures",
  "num_medications",
  "number_diagnoses",
  "A1Cresult",
  "insulin",
  "diabetesMed",
].join(",");

const VALID_ROW = "[60-70),4,2,12,7,None,Steady,Yes";
// Missing time_in_hospital: the row must fail without discarding its neighbours.
const INVALID_ROW = "[60-70),,2,12,7,None,Steady,Yes";

test.describe("clinical flows", () => {
  test("scores a patient and shows the explanation panel", async ({ page }) => {
    test.setTimeout(180_000);
    await page.goto("/score");
    await expect(
      page.getByRole("heading", { name: /score patient/i }),
    ).toBeVisible();

    await page.getByRole("button", { name: /calculate risk/i }).click();

    await expect(page.getByText(/predicted readmission risk/i)).toBeVisible({
      timeout: 40_000,
    });
    // The explanation is computed in the background and polled by the form, so
    // wait for the resolved panel rather than the "computing" placeholder.
    await expect(page.getByText(/top factors:/i).first()).toBeVisible({
      timeout: 150_000,
    });
    // The permalink uses an opaque reference, not a patient identifier.
    await expect(
      page.getByRole("link", { name: /permalink to this assessment/i }),
    ).toHaveAttribute("href", /\/score\/[0-9a-f-]{36}$/);
  });

  test("bulk upload scores valid rows and reports the bad one", async ({ page }) => {
    await page.goto("/bulk");

    await page.setInputFiles("#bulk-file", {
      name: "roster.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(
        [HEADER, VALID_ROW, INVALID_ROW, VALID_ROW].join("\n"),
      ),
    });
    await page.locator('button[type="submit"]').click();

    await expect(page.getByText(/not scored/i).first()).toBeVisible({
      timeout: 60_000,
    });
    // The file is not discarded: two rows were scored.
    await expect(page.getByRole("cell", { name: "2" }).first()).toBeVisible();
  });

  test("model leaderboard lists runs with their metrics", async ({ page }) => {
    await page.goto("/models");
    await expect(
      page.getByRole("heading", { name: /model comparison/i }).first(),
    ).toBeVisible();
    await expect(page.getByText(/pr-auc/i).first()).toBeVisible({ timeout: 20_000 });
  });

  test("fairness page shows subgroup gaps from the API", async ({ page }) => {
    await page.goto("/fairness");
    await expect(page.getByText(/equal[- ]opportunity/i).first()).toBeVisible({
      timeout: 20_000,
    });
  });

  test("a signed-out visitor is redirected to sign in when auth is required", async ({
    page,
  }) => {
    test.skip(
      process.env.AUTH_REQUIRED !== "1",
      "The demo runs with auth disabled; set AUTH_REQUIRED=1 on the server to exercise the gate.",
    );
    await page.context().clearCookies();
    await page.goto("/score");
    await expect(page).toHaveURL(/\/signin/);
    await expect(page.getByRole("heading", { name: /sign in/i })).toBeVisible();
  });
});
