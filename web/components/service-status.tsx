import { ApiError, ApiUnreachableError, api } from "@/lib/server-api";

/**
 * Renders the serving state in plain clinical language. A failure to reach the
 * API is a state of the system, not an error page: the rest of the workspace
 * still loads.
 */
export async function ServiceStatus() {
  try {
    const health = await api.health();
    const ready = health.status === "ok" && health.model_loaded;
    return (
      <div
        className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs"
        role="status"
      >
        <span className="inline-flex items-center gap-2">
          <span
            className={`size-2 rounded-full ${ready ? "bg-teal" : "bg-gold"}`}
            aria-hidden="true"
          />
          <span className="font-medium">
            {ready ? "Serving normally" : "Serving in a reduced state"}
          </span>
        </span>
        <span className="text-ink-soft">
          {health.model_type?.replaceAll("_", " ") ?? "model unknown"} · v
          {health.version}
        </span>
        {health.model_run_id ? (
          <span className="tabular text-ink-soft">
            run {health.model_run_id.slice(0, 8)}
          </span>
        ) : null}
      </div>
    );
  } catch (error) {
    const message =
      error instanceof ApiUnreachableError
        ? "Can't reach the prediction service."
        : error instanceof ApiError
          ? `Prediction service returned ${error.status}.`
          : "Prediction service status unavailable.";
    return (
      <div className="flex items-center gap-2 text-xs" role="status">
        <span className="size-2 rounded-full bg-amber" aria-hidden="true" />
        <span className="font-medium">{message}</span>
        <span className="text-ink-soft">Scoring will fail until it is restored.</span>
      </div>
    );
  }
}
