"use client";

import { useEffect, useMemo, useState } from "react";

import { RiskCard } from "@/components/risk-card";
import { ShapBars } from "@/components/shap-bars";
import { TierScale } from "@/components/tier-scale";
import type {
  ExplainPoll,
  PatientFormValues,
  PredictionResponse,
} from "@/lib/contract";
import {
  ASSISTIVE_NOTE,
  SAMPLE_INPUT_NOTE,
  THRESHOLD_NOTE,
  formatPercent,
  formatPoints,
} from "@/lib/risk";

const AGES = [
  "[0-10)",
  "[10-20)",
  "[20-30)",
  "[30-40)",
  "[40-50)",
  "[50-60)",
  "[60-70)",
  "[70-80)",
  "[80-90)",
  "[90-100)",
];

const A1C_OPTIONS = ["None", "Normal", ">7", ">8"];
const INSULIN_OPTIONS = ["No", "Steady", "Up", "Down"];

const DEFAULT_VALUES: PatientFormValues = {
  age: "[60-70)",
  time_in_hospital: 4,
  num_procedures: 2,
  num_medications: 15,
  number_diagnoses: 7,
  A1Cresult: "None",
  insulin: "No",
  diabetesMed: "Yes",
};

const NUMBER_FIELDS = [
  {
    key: "time_in_hospital",
    label: "Time in hospital (days)",
    min: 1,
    max: 14,
  },
  { key: "num_procedures", label: "Number of procedures", min: 0, max: 6 },
  { key: "num_medications", label: "Number of medications", min: 1, max: 81 },
  { key: "number_diagnoses", label: "Number of diagnoses", min: 1, max: 16 },
] as const;

type NumberKey = (typeof NUMBER_FIELDS)[number]["key"];

export function ScoreForm() {
  const [values, setValues] = useState<PatientFormValues>(DEFAULT_VALUES);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [baseline, setBaseline] = useState<PatientFormValues | null>(null);
  const [explanation, setExplanation] = useState<ExplainPoll | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  const [simulation, setSimulation] = useState<{
    values: PatientFormValues;
    result: PredictionResponse;
  } | null>(null);
  const [simulationError, setSimulationError] = useState<string | null>(null);
  const [simulationPending, setSimulationPending] = useState(false);
  // The LIME payload is ~1 MB of HTML; mount it only when the clinician asks
  // for it instead of shipping it into the DOM with every score.
  const [limeOpen, setLimeOpen] = useState(false);

  // Poll the background explanation job until it settles or gives up.
  useEffect(() => {
    if (!result) return;
    let cancelled = false;
    let attempts = 0;

    const tick = async () => {
      attempts += 1;
      try {
        const response = await fetch(`/api/explain/${result.patient_id}`, {
          cache: "no-store",
        });
        const poll = (await response.json()) as ExplainPoll;
        if (cancelled) return;
        if (poll.state === "pending" && attempts < 20) {
          setTimeout(tick, 1500);
          return;
        }
        setExplanation(poll);
      } catch {
        if (!cancelled) {
          setExplanation({
            state: "failed",
            message: "Explanation polling failed.",
          });
        }
      }
    };

    const handle = setTimeout(tick, 800);
    return () => {
      cancelled = true;
      clearTimeout(handle);
    };
  }, [result]);

  const update = <K extends keyof PatientFormValues>(
    key: K,
    value: PatientFormValues[K],
  ) => setValues((current) => ({ ...current, [key]: value }));

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setPending(true);
    setError(null);
    setExplanation(null);
    setSimulation(null);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(values),
      });
      const payload = (await response.json()) as
        PredictionResponse | { error?: string };

      if (!response.ok) {
        setResult(null);
        setError(
          "error" in payload && payload.error
            ? payload.error
            : "The prediction service rejected this request.",
        );
        return;
      }

      setResult(payload as PredictionResponse);
      setBaseline(values);
      setExplanation({ state: "pending" });
    } catch {
      setResult(null);
      setError("Can't reach the prediction service. Check that the API is running.");
    } finally {
      setPending(false);
    }
  }

  async function runSimulation() {
    setSimulationPending(true);
    setSimulationError(null);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(values),
      });
      const payload = (await response.json()) as
        PredictionResponse | { error?: string };
      if (!response.ok) {
        setSimulationError(
          "error" in payload && payload.error
            ? payload.error
            : "The simulation request was rejected.",
        );
        return;
      }
      setSimulation({ values, result: payload as PredictionResponse });
    } catch {
      setSimulationError("Can't reach the prediction service.");
    } finally {
      setSimulationPending(false);
    }
  }

  const delta = useMemo(() => {
    if (!result || !simulation) return null;
    return simulation.result.risk_score - result.risk_score;
  }, [result, simulation]);

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <form
        onSubmit={submit}
        className="panel p-5"
        aria-labelledby="patient-form-title"
      >
        <h2 id="patient-form-title" className="text-lg font-semibold">
          Patient demographics &amp; clinical profile
        </h2>
        <p className="mt-1 text-[13px] text-ink-soft">{SAMPLE_INPUT_NOTE}</p>

        <fieldset className="mt-4 grid gap-4 sm:grid-cols-2">
          <legend className="sr-only">Clinical inputs</legend>

          <div>
            <label className="field-label" htmlFor="age">
              Age bracket
            </label>
            <select
              id="age"
              className="field"
              value={values.age}
              onChange={(event) => update("age", event.target.value)}
            >
              {AGES.map((age) => (
                <option key={age} value={age}>
                  {age}
                </option>
              ))}
            </select>
          </div>

          {NUMBER_FIELDS.map((field) => (
            <div key={field.key}>
              <label className="field-label" htmlFor={field.key}>
                {field.label}
              </label>
              <input
                id={field.key}
                className="field tabular"
                type="number"
                inputMode="numeric"
                min={field.min}
                max={field.max}
                step={1}
                required
                value={values[field.key as NumberKey]}
                onChange={(event) =>
                  update(
                    field.key as NumberKey,
                    Number(event.target.value) as PatientFormValues[NumberKey],
                  )
                }
              />
              <p className="mt-1 text-[11px] text-ink-soft">
                {field.min}–{field.max}
              </p>
            </div>
          ))}

          <div>
            <label className="field-label" htmlFor="A1Cresult">
              A1C result
            </label>
            <select
              id="A1Cresult"
              className="field"
              value={values.A1Cresult}
              onChange={(event) => update("A1Cresult", event.target.value)}
            >
              {A1C_OPTIONS.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="field-label" htmlFor="insulin">
              Insulin status
            </label>
            <select
              id="insulin"
              className="field"
              value={values.insulin}
              onChange={(event) => update("insulin", event.target.value)}
            >
              {INSULIN_OPTIONS.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
            </select>
          </div>

          <fieldset className="sm:col-span-2">
            <legend className="field-label">Prescribed diabetes medication?</legend>
            <div className="flex gap-4">
              {(["No", "Yes"] as const).map((option) => (
                <label key={option} className="flex items-center gap-2 text-sm">
                  <input
                    type="radio"
                    name="diabetesMed"
                    value={option}
                    checked={values.diabetesMed === option}
                    onChange={() => update("diabetesMed", option)}
                  />
                  {option}
                </label>
              ))}
            </div>
          </fieldset>
        </fieldset>

        <div className="mt-6 flex flex-wrap items-center gap-3">
          <button type="submit" className="btn-primary" disabled={pending}>
            {pending ? "Scoring…" : "Calculate risk & explain"}
          </button>
          <span className="text-[11px] text-ink-soft">{ASSISTIVE_NOTE}</span>
        </div>

        {error ? (
          <p
            role="alert"
            className="mt-4 rounded border border-amber/40 bg-amber/5 p-3 text-sm text-ink"
          >
            {error}
          </p>
        ) : null}
      </form>

      <div className="space-y-4">
        {result ? (
          <>
            <RiskCard
              score={result.risk_score}
              tier={result.risk_tier}
              inferenceMs={result.inference_ms}
              threshold={result.threshold}
              calibrated={result.calibrated}
              patientId={result.patient_id}
            />
            <TierScale score={result.risk_score} tier={result.risk_tier} />
            <p className="text-[11px] leading-relaxed text-ink-soft">
              {THRESHOLD_NOTE}
            </p>

            <section className="panel p-5" aria-labelledby="explanation-title">
              <h2 id="explanation-title" className="text-lg font-semibold">
                Why this estimate
              </h2>
              {explanation?.state === "ready" ? (
                <>
                  <p className="mt-1 text-[13px] text-ink-soft">
                    Top factors:{" "}
                    {explanation.data.top_risk_factors.join(", ") || "none returned"}
                  </p>
                  <div className="mt-4">
                    <ShapBars values={explanation.data.shap_values} />
                  </div>
                  {explanation.data.lime_html ? (
                    <details
                      className="mt-4"
                      onToggle={(event) => setLimeOpen(event.currentTarget.open)}
                    >
                      <summary className="cursor-pointer text-sm font-medium">
                        LIME explanation (generated locally)
                      </summary>
                      {limeOpen ? (
                        <iframe
                          title="LIME feature explanation"
                          sandbox=""
                          srcDoc={explanation.data.lime_html}
                          className="mt-2 h-72 w-full rounded border border-rule bg-white"
                        />
                      ) : (
                        <p className="mt-2 text-xs text-ink-soft">
                          Expand to render the generated LIME view.
                        </p>
                      )}
                    </details>
                  ) : null}
                </>
              ) : explanation?.state === "failed" ? (
                <p className="mt-2 text-sm text-ink-soft">
                  The score is valid, but the per-patient explanation could not be
                  produced: {explanation.message}
                </p>
              ) : explanation?.state === "missing" ? (
                <p className="mt-2 text-sm text-ink-soft">
                  The explanation expired before it could be retrieved. Re-score the
                  patient to regenerate it.
                </p>
              ) : (
                <p className="mt-2 text-sm text-ink-soft" role="status">
                  Computing SHAP and LIME contributions…
                </p>
              )}
            </section>

            {baseline ? (
              <section className="panel p-5" aria-labelledby="sandbox-title">
                <h2 id="sandbox-title" className="text-lg font-semibold">
                  What-if sandbox
                </h2>
                <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">
                  Adjust the values and re-score to see how the estimate would move. The
                  result is another model prediction, not a clinical score.
                </p>
                <div className="mt-3 grid gap-3 sm:grid-cols-2">
                  {NUMBER_FIELDS.map((field) => (
                    <div key={field.key}>
                      <label className="field-label" htmlFor={`sb-${field.key}`}>
                        {field.label}
                      </label>
                      <input
                        id={`sb-${field.key}`}
                        type="number"
                        inputMode="numeric"
                        className="field tabular"
                        min={field.min}
                        max={field.max}
                        step={1}
                        value={values[field.key as NumberKey]}
                        onChange={(event) =>
                          update(
                            field.key as NumberKey,
                            Number(event.target.value) as PatientFormValues[NumberKey],
                          )
                        }
                      />
                    </div>
                  ))}
                </div>
                <button
                  type="button"
                  className="btn-secondary mt-3"
                  onClick={runSimulation}
                  disabled={simulationPending}
                >
                  {simulationPending ? "Re-scoring…" : "Re-score simulation"}
                </button>

                {simulationError ? (
                  <p role="alert" className="mt-2 text-sm text-amber">
                    {simulationError}
                  </p>
                ) : null}

                {simulation && delta !== null ? (
                  <div className="mt-4 border-t border-rule pt-3 text-sm" role="status">
                    <p>
                      Baseline:{" "}
                      <span className="tabular">
                        {formatPercent(result.risk_score)}
                      </span>{" "}
                      → Simulated:{" "}
                      <span className="tabular">
                        {formatPercent(simulation.result.risk_score)}
                      </span>{" "}
                      <span className="tabular font-medium">
                        ({formatPoints(delta)})
                      </span>
                    </p>
                    <p className="mt-1 text-[12px] text-ink-soft">
                      Simulated tier: {simulation.result.risk_tier}. Inputs changed:
                      listed values above; everything else stayed at the baseline.
                    </p>
                  </div>
                ) : null}
              </section>
            ) : null}
          </>
        ) : (
          <section className="panel p-5">
            <h2 className="text-lg font-semibold">No assessment yet</h2>
            <p className="mt-2 text-sm leading-relaxed text-ink-soft">
              Enter the patient profile and run an assessment. The result card, the risk
              band and the per-patient explanation appear here. Nothing is pre-filled
              with a pretend score.
            </p>
          </section>
        )}
      </div>
    </div>
  );
}
