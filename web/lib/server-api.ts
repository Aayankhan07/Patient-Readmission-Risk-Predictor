/**
 * Server-side client for the FastAPI service.
 *
 * Only server components and route handlers may import this module: the API
 * base URL is a server configuration value and must never reach the browser.
 */
import { cookies } from "next/headers";

import type {
  ExplainPoll,
  ExplainResponse,
  FairnessResponse,
  HealthStatus,
  ModelsResponse,
  PredictionResponse,
} from "./contract";

const API_BASE = (process.env.PRRP_API_URL ?? "http://localhost:8000").replace(
  /\/+$/,
  "",
);

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export class ApiUnreachableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ApiUnreachableError";
  }
}

/**
 * Forwards the session token to FastAPI when the deployment requires auth.
 * The token lives in an httpOnly cookie, so it is never readable by client JS.
 */
async function authHeaders(): Promise<Record<string, string>> {
  try {
    const store = await cookies();
    const token = store.get("prrp_token")?.value;
    return token ? { authorization: `Bearer ${token}` } : {};
  } catch {
    return {};
  }
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  timeoutMs = 10_000,
): Promise<T> {
  if (typeof window !== "undefined") {
    throw new Error("server-api must not be imported by client components");
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      cache: "no-store",
      signal: AbortSignal.timeout(timeoutMs),
      headers: {
        ...(init.body ? { "content-type": "application/json" } : {}),
        ...(await authHeaders()),
        ...init.headers,
      },
    });
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new ApiUnreachableError(`Prediction service unreachable: ${reason}`);
  }

  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new ApiError(
      detail || `Prediction service returned ${response.status}`,
      response.status,
    );
  }

  return (await response.json()) as T;
}

export const api = {
  health(): Promise<HealthStatus> {
    return request<HealthStatus>("/health", {}, 4_000);
  },

  models(): Promise<ModelsResponse> {
    return request<ModelsResponse>("/models", {}, 20_000);
  },

  fairness(): Promise<FairnessResponse> {
    return request<FairnessResponse>("/fairness", {}, 10_000);
  },

  predict(body: unknown): Promise<PredictionResponse> {
    return request<PredictionResponse>(
      "/predict",
      { method: "POST", body: JSON.stringify(body) },
      15_000,
    );
  },

  predictBatch(patients: unknown[], requestId?: string) {
    return request<{
      request_id: string;
      model_version: string;
      threshold: number;
      scored: number;
      failed: number;
      results: {
        index: number;
        patient_id: string | null;
        risk_score: number | null;
        risk_tier: string | null;
        error: string | null;
      }[];
    }>(
      "/predict/batch",
      { method: "POST", body: JSON.stringify({ patients, request_id: requestId }) },
      120_000,
    );
  },

  prediction(patientId: string) {
    return request<{
      seq: number;
      patient_ref: string;
      recorded_at: string;
      actor: string;
      actor_role: string;
      entry_hash: string;
      risk_score: number;
      risk_tier: string;
      model_version: string;
      inference_ms: number | null;
      features: Record<string, string | number>;
    }>(`/predictions/${encodeURIComponent(patientId)}`, {}, 10_000);
  },

  audit(limit = 50, beforeSeq?: number) {
    const query = new URLSearchParams({ limit: String(limit) });
    if (beforeSeq) query.set("before_seq", String(beforeSeq));
    return request<{
      events: {
        seq: number;
        event_id: string;
        recorded_at: string;
        actor: string;
        actor_role: string;
        action: string;
        patient_ref: string | null;
        payload: Record<string, unknown>;
        prev_hash: string;
        entry_hash: string;
      }[];
      next_before_seq: number | null;
    }>(`/audit?${query.toString()}`, {}, 10_000);
  },

  auditVerify() {
    return request<{
      verified: boolean;
      events: number;
      anchors: number;
      head: string | null;
      broken: Record<string, unknown> | null;
    }>("/audit/verify", {}, 10_000);
  },

  async explain(patientId: string): Promise<ExplainPoll> {
    let response: Response;
    try {
      response = await fetch(
        `${API_BASE}/explain/${encodeURIComponent(patientId)}`,
        {
          cache: "no-store",
          signal: AbortSignal.timeout(10_000),
          headers: await authHeaders(),
        },
      );
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      return { state: "failed", message: `Explanation service unreachable: ${reason}` };
    }

    if (response.status === 202) {
      return { state: "pending" };
    }
    if (response.status === 404) {
      return { state: "missing" };
    }
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      return { state: "failed", message: detail || `HTTP ${response.status}` };
    }
    return { state: "ready", data: (await response.json()) as ExplainResponse };
  },
};
