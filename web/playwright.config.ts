import { defineConfig, devices } from "@playwright/test";

/**
 * Browser flows for the five critical paths (P2b acceptance criteria).
 *
 * Expects the API on :8000 and the app on :3000, both already running:
 *   uvicorn api.main:app --port 8000
 *   PRRP_API_URL=http://127.0.0.1:8000 npm run dev
 *
 * The signed-out test only runs when AUTH_REQUIRED=1 is set for the server under
 * test, because the local demo intentionally runs with auth disabled.
 */
export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  expect: { timeout: 20_000 },
  fullyParallel: false,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: process.env.PRRP_WEB_URL ?? "http://127.0.0.1:3000",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});
