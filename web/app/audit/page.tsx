import { Note, PageHeader, Panel } from "@/components/page-header";
import { ApiError, ApiUnreachableError, api } from "@/lib/server-api";

export const dynamic = "force-dynamic";

function shortHash(value: string | null): string {
  return value ? `${value.slice(0, 10)}…` : "—";
}

export default async function AuditPage() {
  try {
    const [audit, chain] = await Promise.all([api.audit(50), api.auditVerify()]);

    return (
      <>
        <PageHeader eyebrow="Compliance" title="Audit trail">
          Every scored encounter, batch row, outcome and audit read, in append order.
          Rows carry a hash chain: altering one breaks verification at that point.
          Patient references are hashed per request, so this view cannot re-identify
          anyone.
        </PageHeader>

        <div className="mb-5 flex flex-wrap items-center gap-x-6 gap-y-1 text-xs">
          <span className="inline-flex items-center gap-2">
            <span
              className={`size-2 rounded-full ${chain.verified ? "bg-teal" : "bg-amber"}`}
              aria-hidden="true"
            />
            <strong className="font-medium">
              {chain.verified ? "Chain verified" : "Chain broken"}
            </strong>
          </span>
          <span className="text-ink-soft">{chain.events} events</span>
          <span className="text-ink-soft">{chain.anchors} retention anchors</span>
          <span className="tabular text-ink-soft">head {shortHash(chain.head)}</span>
        </div>

        {chain.broken ? (
          <Panel className="mb-5">
            <p role="alert" className="text-sm">
              Verification failed at event {String(chain.broken.seq)}:{" "}
              {String(chain.broken.reason)}. Treat the audit store as compromised and
              investigate before continuing.
            </p>
          </Panel>
        ) : null}

        <Panel className="overflow-x-auto">
          <table className="table-base">
            <caption className="sr-only">Audit events, newest first</caption>
            <thead>
              <tr>
                <th scope="col">Seq</th>
                <th scope="col">Recorded</th>
                <th scope="col">Actor</th>
                <th scope="col">Role</th>
                <th scope="col">Action</th>
                <th scope="col">Score / tier</th>
                <th scope="col">Patient ref</th>
                <th scope="col">Entry hash</th>
              </tr>
            </thead>
            <tbody>
              {audit.events.length === 0 ? (
                <tr>
                  <td colSpan={8} className="text-ink-soft">
                    No audit events yet. Score a patient to create the first one.
                  </td>
                </tr>
              ) : (
                audit.events.map((event) => (
                  <tr key={event.event_id}>
                    <td className="tabular">{event.seq}</td>
                    <td className="tabular whitespace-nowrap">
                      {event.recorded_at.replace("T", " ").slice(0, 19)}
                    </td>
                    <td className="truncate" title={event.actor}>
                      {event.actor}
                    </td>
                    <td>{event.actor_role}</td>
                    <td>{event.action}</td>
                    <td className="tabular">
                      {typeof event.payload.risk_score === "number"
                        ? `${(event.payload.risk_score * 100).toFixed(1)}%`
                        : "—"}
                      {typeof event.payload.risk_tier === "string" ? (
                        <span className="ml-1 text-ink-soft">
                          {event.payload.risk_tier}
                        </span>
                      ) : null}
                    </td>
                    <td className="tabular" title={event.patient_ref ?? undefined}>
                      {shortHash(event.patient_ref)}
                    </td>
                    <td className="tabular" title={event.entry_hash}>
                      {shortHash(event.entry_hash)}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
          <Note>
            Newest 50 events. There is no endpoint that edits or deletes an event;
            retention is a separate, archived operation with its own anchor.
          </Note>
        </Panel>
      </>
    );
  } catch (error) {
    const message =
      error instanceof ApiUnreachableError
        ? "Can't reach the prediction service, so the audit trail is unavailable."
        : error instanceof ApiError && (error.status === 401 || error.status === 403)
          ? "The audit trail requires a signed-in clinician."
          : error instanceof ApiError
            ? `The audit request failed (HTTP ${error.status}).`
            : "The audit trail could not be loaded.";

    return (
      <>
        <PageHeader eyebrow="Compliance" title="Audit trail" />
        <Panel>
          <p role="alert" className="text-sm">
            {message}
          </p>
        </Panel>
      </>
    );
  }
}
