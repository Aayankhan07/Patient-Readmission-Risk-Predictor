import Link from "next/link";

import { Note, PageHeader, Panel } from "@/components/page-header";
import { RiskCard } from "@/components/risk-card";
import { ApiError, ApiUnreachableError, api } from "@/lib/server-api";

export const dynamic = "force-dynamic";

/**
 * Deep link to a past assessment (P2b acceptance: no PHI in URLs).
 *
 * `ref` is the opaque UUID returned by POST /predict. The store keeps only its
 * SHA-256, so this page can show a stored score without holding an identifier
 * that could be traced back to a patient.
 */
export default async function StoredScorePage({
  params,
}: {
  params: Promise<{ ref: string }>;
}) {
  const { ref } = await params;

  try {
    const stored = await api.prediction(ref);

    return (
      <>
        <PageHeader eyebrow="Stored assessment" title="Past risk assessment">
          A score recorded in the append-only audit trail. It is the value the model
          produced at that time; the model may since have been retrained, which is why
          the version is shown.
        </PageHeader>

        <div className="grid gap-5 lg:grid-cols-2">
          <RiskCard
            score={stored.risk_score}
            tier={stored.risk_tier}
            inferenceMs={stored.inference_ms ?? 0}
          />

          <Panel>
            <h2 className="text-sm font-semibold">Provenance</h2>
            <dl className="mt-3 space-y-2 text-xs">
              <div className="flex justify-between gap-4">
                <dt className="text-ink-soft">Recorded</dt>
                <dd className="tabular">
                  {stored.recorded_at.replace("T", " ").slice(0, 19)}
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-ink-soft">Model</dt>
                <dd className="truncate" title={stored.model_version}>
                  {stored.model_version}
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-ink-soft">Scored by</dt>
                <dd className="truncate" title={stored.actor}>
                  {stored.actor} ({stored.actor_role})
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-ink-soft">Audit sequence</dt>
                <dd className="tabular">{stored.seq}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-ink-soft">Entry hash</dt>
                <dd className="tabular truncate" title={stored.entry_hash}>
                  {stored.entry_hash.slice(0, 16)}…
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-ink-soft">Patient reference</dt>
                <dd className="tabular truncate" title={stored.patient_ref}>
                  {stored.patient_ref.slice(0, 16)}…
                </dd>
              </div>
            </dl>
          </Panel>
        </div>

        <Panel className="mt-5">
          <h2 className="text-sm font-semibold">
            Inputs recorded with this assessment
          </h2>
          {Object.keys(stored.features).length === 0 ? (
            <p className="mt-2 text-sm text-ink-soft">
              This assessment was recorded without an input snapshot.
            </p>
          ) : (
            <table className="table-base mt-3">
              <caption className="sr-only">
                Clinical inputs stored with the score
              </caption>
              <thead>
                <tr>
                  <th scope="col">Field</th>
                  <th scope="col">Value</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(stored.features).map(([key, value]) => (
                  <tr key={key}>
                    <td>{key}</td>
                    <td className="tabular">{String(value)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <Note>
            Values are what the model received, not a clinical summary. A stored
            assessment never changes: corrections are new assessments.
          </Note>
        </Panel>

        <p className="mt-5 text-sm">
          <Link className="underline underline-offset-2" href="/score">
            Score another patient
          </Link>
        </p>
      </>
    );
  } catch (error) {
    const message =
      error instanceof ApiUnreachableError
        ? "Can't reach the prediction service, so this assessment can't be loaded."
        : error instanceof ApiError && error.status === 404
          ? "No assessment is stored for that reference."
          : error instanceof ApiError && (error.status === 401 || error.status === 403)
            ? "This assessment requires a signed-in clinician."
            : error instanceof ApiError
              ? `The request failed (HTTP ${error.status}).`
              : "This assessment could not be loaded.";

    return (
      <>
        <PageHeader eyebrow="Stored assessment" title="Past risk assessment" />
        <Panel>
          <p role="alert" className="text-sm">
            {message}
          </p>
          <p className="mt-3 text-sm">
            <Link className="underline underline-offset-2" href="/score">
              Back to scoring
            </Link>
          </p>
        </Panel>
      </>
    );
  }
}
