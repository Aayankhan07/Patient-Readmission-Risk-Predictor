/**
 * The web app's view of the API contract.
 *
 * Every request/response shape below is taken from `lib/schema.ts`, which is
 * generated from FastAPI's `/openapi.json` by `npm run sync:contract`. Nothing
 * here is hand-maintained, so a backend schema change surfaces as a type error
 * in this package instead of a runtime surprise.
 */
import type { components } from "./schema";

export type PredictionResponse = components["schemas"]["PredictionResponse"];
export type ExplainResponse = components["schemas"]["ExplainResponse"];
export type ModelInfo = components["schemas"]["ModelInfo"];
export type ModelsResponse = components["schemas"]["ModelsResponse"];
export type FairnessResponse = components["schemas"]["FairnessResponse"];
export type SliceSummary = components["schemas"]["SliceSummary"];
export type SubgroupRow = components["schemas"]["SubgroupRow"];

/** Fields accepted by POST /predict that the single-patient form exposes. */
export interface PatientFormValues {
  age: string;
  time_in_hospital: number;
  num_procedures: number;
  num_medications: number;
  number_diagnoses: number;
  A1Cresult: string;
  insulin: string;
  diabetesMed: string;
}

/**
 * `/health` returns a plain dict rather than a Pydantic model, so it has no
 * generated schema; this interface mirrors `api/routes/health.py`.
 */
export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  preprocessor_loaded: boolean;
  version: string;
  model_type: string | null;
  model_run_id: string | null;
  dataset_sha256: string | null;
  decision_threshold: number | null;
  calibrated: boolean;
}

export type ExplainPoll =
  | { state: "pending" }
  | { state: "ready"; data: ExplainResponse }
  | { state: "missing" }
  | { state: "failed"; message: string };
