import Link from "next/link";

import {
  asRiskTier,
  formatPercent,
  RISK_BANDS,
  TIER_HEX,
  TIER_LABELS,
} from "@/lib/risk";

export function RiskCard({
  score,
  tier,
  inferenceMs,
  threshold,
  calibrated,
  patientId,
}: {
  score: number;
  tier: string;
  inferenceMs: number;
  threshold?: number | null;
  calibrated?: boolean;
  /** Opaque scoring reference; enables the permalink to the stored assessment. */
  patientId?: string;
}) {
  const known = asRiskTier(tier);
  const color = known ? TIER_HEX[known] : "#6B6B6E";
  const label = known ? TIER_LABELS[known] : `${tier} risk`;

  return (
    <div
      className="panel border-l-4 p-5"
      style={{ borderLeftColor: color }}
      aria-live="polite"
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="eyebrow">Predicted readmission risk</p>
          <p className="mt-1 font-serif text-4xl font-semibold tabular">
            {formatPercent(score)}
          </p>
          <p className="mt-2 max-w-xs text-[13px] leading-relaxed text-ink-soft">
            Estimated chance of readmission within 30 days of discharge.
          </p>
        </div>
        <span
          className="rounded border px-3 py-1 text-[11px] font-medium uppercase tracking-wide"
          style={{ borderColor: color, color, backgroundColor: `${color}1a` }}
        >
          {label}
        </span>
      </div>

      <dl className="mt-4 flex flex-wrap gap-x-6 gap-y-2 border-t border-rule pt-3 text-xs">
        <div className="flex gap-1.5">
          <dt className="text-ink-soft">Inference latency:</dt>
          <dd className="tabular">{inferenceMs.toFixed(1)} ms</dd>
        </div>
        <div className="flex gap-1.5">
          <dt className="text-ink-soft">Risk bands:</dt>
          <dd className="tabular">
            below {RISK_BANDS.lowMaxPercent}% Low · {RISK_BANDS.lowMaxPercent}–
            {RISK_BANDS.highMinPercent}% Medium · above{" "}
            {RISK_BANDS.highMinPercent}% High
          </dd>
        </div>
        {typeof threshold === "number" ? (
          <div className="flex gap-1.5">
            <dt className="text-ink-soft">Decision threshold:</dt>
            <dd className="tabular">{threshold.toFixed(3)}</dd>
          </div>
        ) : null}
        {calibrated ? (
          <div className="flex gap-1.5">
            <dt className="text-ink-soft">Probabilities:</dt>
            <dd>Platt-calibrated</dd>
          </div>
        ) : null}
      </dl>
      {patientId ? (
        <p className="mt-3 border-t border-rule pt-2 text-[11px] leading-relaxed text-ink-soft">
          <Link
            className="underline underline-offset-2"
            href={`/score/${patientId}`}
          >
            Permalink to this assessment
          </Link>{" "}
          — the URL carries an opaque reference, never a patient identifier.
        </p>
      ) : null}
    </div>
  );
}
