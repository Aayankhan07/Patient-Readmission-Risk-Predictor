"use client";

import { useState } from "react";

import type { BulkFailure, BulkResponse } from "@/lib/bulk-types";
import { formatPercent, TIER_HEX, asRiskTier } from "@/lib/risk";

async function downloadCsv(csv: string) {
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "scored_patient_readmissions.csv";
  anchor.click();
  URL.revokeObjectURL(url);
}

export function BulkUploader() {
  const [file, setFile] = useState<File | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BulkResponse | null>(null);

  async function upload(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file) {
      setError("Choose a CSV file first.");
      return;
    }
    setPending(true);
    setError(null);
    setResult(null);

    const body = new FormData();
    body.append("file", file);

    try {
      const response = await fetch("/api/bulk", { method: "POST", body });
      const payload = (await response.json()) as BulkResponse | BulkFailure;
      if (!response.ok || "error" in payload) {
        setError("error" in payload ? payload.error : "The upload was rejected.");
        return;
      }
      setResult(payload);
    } catch {
      setError("Can't reach the scoring service. Check that the API is running.");
    } finally {
      setPending(false);
    }
  }

  return (
    <div className="space-y-5">
      <form onSubmit={upload} className="panel p-5">
        <label className="field-label" htmlFor="bulk-file">
          Patient roster (CSV)
        </label>
        <p className="mb-2 text-[12px] text-ink-soft">
          One row per patient. Required columns: age, time_in_hospital, num_procedures,
          num_medications, number_diagnoses, A1Cresult, insulin, diabetesMed. Up to 500
          rows.
        </p>
        <div className="flex flex-wrap items-center gap-3">
          <input
            id="bulk-file"
            type="file"
            accept=".csv,text/csv"
            onChange={(event) => setFile(event.target.files?.[0] ?? null)}
            className="text-sm"
          />
          <button type="submit" className="btn-primary" disabled={pending}>
            {pending ? "Scoring roster…" : "Run bulk risk score"}
          </button>
        </div>
        {error ? (
          <p
            role="alert"
            className="mt-3 rounded border border-amber/40 bg-amber/5 p-3 text-sm"
          >
            {error}
          </p>
        ) : null}
      </form>

      {result ? (
        <>
          <section className="panel p-5" aria-labelledby="bulk-summary-title">
            <h2 id="bulk-summary-title" className="text-lg font-semibold">
              Cohort summary
            </h2>
            <dl className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-6">
              {[
                { label: "Rows", value: result.summary.total, color: undefined },
                { label: "Scored", value: result.summary.scored, color: undefined },
                { label: "Low", value: result.summary.low, color: TIER_HEX.low },
                {
                  label: "Medium",
                  value: result.summary.medium,
                  color: TIER_HEX.medium,
                },
                { label: "High", value: result.summary.high, color: TIER_HEX.high },
                {
                  label: "Not scored",
                  value: result.summary.invalid + result.summary.failed,
                  color: undefined,
                },
              ].map((item) => (
                <div key={item.label}>
                  <dt className="eyebrow">{item.label}</dt>
                  <dd
                    className="tabular text-2xl font-semibold"
                    style={item.color ? { color: item.color } : undefined}
                  >
                    {item.value}
                  </dd>
                </div>
              ))}
            </dl>

            {result.summary.high > 0 ? (
              <p className="mt-4 border-l-2 border-amber pl-3 text-sm">
                {result.summary.high} patient
                {result.summary.high === 1 ? "" : "s"} scored above the {65}% high-risk
                band and may need priority transitional care.
              </p>
            ) : null}

            <button
              type="button"
              className="btn-secondary mt-4"
              onClick={() => downloadCsv(result.csv)}
            >
              Download scored CSV
            </button>
          </section>

          {result.invalid.length > 0 ? (
            <section className="panel p-5" aria-labelledby="bulk-invalid-title">
              <h2 id="bulk-invalid-title" className="text-lg font-semibold">
                Rows that could not be scored
              </h2>
              <ul className="mt-2 space-y-1 text-sm">
                {result.invalid.map((row) => (
                  <li key={row.line} className="text-ink-soft">
                    <span className="tabular">Line {row.line}:</span> {row.message}
                  </li>
                ))}
              </ul>
            </section>
          ) : null}

          <section
            className="panel overflow-x-auto p-5"
            aria-labelledby="bulk-table-title"
          >
            <h2 id="bulk-table-title" className="text-lg font-semibold">
              Scored patients
            </h2>
            <table className="table-base mt-3">
              <caption className="sr-only">
                Per-row readmission risk for the uploaded roster
              </caption>
              <thead>
                <tr>
                  <th scope="col">Line</th>
                  <th scope="col">Age</th>
                  <th scope="col">Days</th>
                  <th scope="col">Meds</th>
                  <th scope="col">Diagnoses</th>
                  <th scope="col">Risk</th>
                  <th scope="col">Tier</th>
                </tr>
              </thead>
              <tbody>
                {result.rows.map((row) => {
                  const tier = row.risk_tier ? asRiskTier(row.risk_tier) : null;
                  return (
                    <tr key={row.line}>
                      <td className="tabular">{row.line}</td>
                      <td>{row.values.age}</td>
                      <td className="tabular">{row.values.time_in_hospital}</td>
                      <td className="tabular">{row.values.num_medications}</td>
                      <td className="tabular">{row.values.number_diagnoses}</td>
                      <td className="tabular">
                        {row.risk_score === null
                          ? (row.error ?? "—")
                          : formatPercent(row.risk_score)}
                      </td>
                      <td>
                        {tier ? (
                          <span className="inline-flex items-center gap-1.5">
                            <span
                              className="size-2 rounded-full"
                              style={{ backgroundColor: TIER_HEX[tier] }}
                              aria-hidden="true"
                            />
                            <span className="capitalize">{tier}</span>
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </section>
        </>
      ) : null}
    </div>
  );
}
