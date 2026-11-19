import { Note, PageHeader, Panel } from "@/components/page-header";
import { ServiceStatus } from "@/components/service-status";
import type { HealthStatus, ModelsResponse } from "@/lib/contract";
import { ApiError, ApiUnreachableError, api } from "@/lib/server-api";

export const dynamic = "force-dynamic";

async function load(): Promise<{
  models: ModelsResponse["models"];
  health: HealthStatus | null;
  error: string | null;
}> {
  const [modelsResult, healthResult] = await Promise.allSettled([
    api.models(),
    api.health(),
  ]);

  const error =
    modelsResult.status === "rejected"
      ? modelsResult.reason instanceof ApiUnreachableError
        ? "Can't reach the prediction service, so the leaderboard is empty."
        : modelsResult.reason instanceof ApiError
          ? `The leaderboard request failed (HTTP ${modelsResult.reason.status}).`
          : "The leaderboard could not be loaded."
      : null;

  return {
    models: modelsResult.status === "fulfilled" ? modelsResult.value.models : [],
    health: healthResult.status === "fulfilled" ? healthResult.value : null,
    error,
  };
}

export default async function ModelsPage() {
  const { models, health, error } = await load();

  return (
    <>
      <PageHeader eyebrow="Leaderboard & methodology" title="Model comparison">
        Every model the platform has logged, ranked by PR-AUC — the metric that
        matters for an 11% positive rate. The model currently serving scores is
        marked as the champion.
      </PageHeader>
      <div className="mb-5">
        <ServiceStatus />
      </div>

      {error ? (
        <Panel>
          <p role="alert" className="text-sm">
            {error}
          </p>
        </Panel>
      ) : null}

      <Panel className="overflow-x-auto">
        <table className="table-base">
          <caption className="sr-only">Registered models by PR-AUC</caption>
          <thead>
            <tr>
              <th scope="col">Rank</th>
              <th scope="col">Model</th>
              <th scope="col">PR-AUC</th>
              <th scope="col">ROC-AUC</th>
              <th scope="col">F1</th>
              <th scope="col">Accuracy</th>
              <th scope="col">Status</th>
            </tr>
          </thead>
          <tbody>
            {models.length === 0 ? (
              <tr>
                <td colSpan={7} className="text-ink-soft">
                  No logged runs with metrics. Train the pipeline
                  (<code>python -m scripts.train_baselines</code>) and reload.
                </td>
              </tr>
            ) : (
              models.map((model, index) => (
                <tr key={`${model.name}-${index}`}>
                  <td className="tabular">{index + 1}</td>
                  <td>
                    <span className="inline-flex items-center gap-1.5">
                      {model.is_champion ? (
                        <span
                          className="size-2 rounded-full bg-teal"
                          aria-hidden="true"
                        />
                      ) : null}
                      <span className={model.is_champion ? "font-medium" : ""}>
                        {model.name}
                      </span>
                    </span>
                  </td>
                  <td className="tabular">{model.pr_auc.toFixed(4)}</td>
                  <td className="tabular">{model.roc_auc.toFixed(4)}</td>
                  <td className="tabular">{model.f1.toFixed(4)}</td>
                  <td className="tabular">{model.accuracy.toFixed(4)}</td>
                  <td className="text-ink-soft">{model.stage}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
        <Note>
          A zero with &ldquo;metrics unavailable&rdquo; means the served model has
          no logged evaluation — the table reports that honestly instead of
          inventing a score.
        </Note>
      </Panel>

      <div className="mt-5 grid gap-5 md:grid-cols-2">
        <Panel tag="Provenance" title="What is serving">
          {health ? (
            <dl className="space-y-2 text-sm">
              {[
                ["Model", health.model_type?.replaceAll("_", " ") ?? "unknown"],
                ["Run", health.model_run_id ?? "not reported"],
                [
                  "Decision threshold",
                  typeof health.decision_threshold === "number"
                    ? health.decision_threshold.toFixed(3)
                    : "not reported",
                ],
                ["Calibrated", health.calibrated ? "yes (Platt)" : "no"],
                [
                  "Dataset SHA-256",
                  health.dataset_sha256
                    ? `${health.dataset_sha256.slice(0, 16)}…`
                    : "not reported",
                ],
              ].map(([label, value]) => (
                <div key={label} className="flex justify-between gap-4">
                  <dt className="text-ink-soft">{label}</dt>
                  <dd className="tabular truncate text-right" title={String(value)}>
                    {value}
                  </dd>
                </div>
              ))}
            </dl>
          ) : (
            <p className="text-sm text-ink-soft">
              Lineage is unavailable while the service is unreachable.
            </p>
          )}
        </Panel>

        <Panel tag="Method" title="How these numbers were produced">
          <ul className="space-y-2 text-sm text-ink-soft">
            <li>
              UCI <em>Diabetes 130-US hospitals</em>, 100,111 analytic encounters
              after cohort filters; 30-day readmission at 11.3% prevalence.
            </li>
            <li>
              Patient-level 70/15/15 split; 5-fold patient-grouped
              cross-validation; no resampling.
            </li>
            <li>
              Bootstrap 95% intervals on the holdout; Platt calibration fitted on
              validation predictions.
            </li>
          </ul>
        </Panel>
      </div>

      <Note>
        ROC and PR curves are intentionally not drawn here. The API reports
        aggregate metrics only, and the previous dashboard interpolated curve
        shapes from a single AUC value — an illustration masquerading as
        evidence. Serving logged curve points is a P1 item; until then this page
        shows the numbers and nothing that looks like a measurement it does not
        have.
      </Note>
    </>
  );
}
