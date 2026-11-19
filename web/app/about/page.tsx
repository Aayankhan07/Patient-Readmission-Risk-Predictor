import Link from "next/link";

import { Note, PageHeader, Panel } from "@/components/page-header";
import { ASSISTIVE_NOTE } from "@/lib/risk";

export default function AboutPage() {
  return (
    <>
      <PageHeader eyebrow="Clinical methodology" title="About this tool">
        A decision-support workspace that estimates the probability of readmission
        within 30 days of discharge for diabetic inpatients, on the UCI &ldquo;Diabetes
        130-US hospitals&rdquo; cohort.
      </PageHeader>

      <div className="grid gap-5 md:grid-cols-2">
        <Panel title="Method">
          <ul className="space-y-2 text-sm leading-relaxed">
            <li>
              Cohort: 101,766 encounters reduced to 100,111 analytic encounters across
              70,436 patients after excluding hospice and death discharges, invalid
              gender records and columns missing more than 40% of values.
            </li>
            <li>
              Split: 70/15/15 by patient (<code>patient_nbr</code>), asserted to have
              zero patient overlap, so a patient never appears in two splits.
            </li>
            <li>
              Models: a majority-class reference, logistic regression and XGBoost,
              trained at the natural 11.3% prevalence with no synthetic oversampling.
            </li>
            <li>
              Calibration: Platt scaling fitted on validation predictions, so a 20%
              estimate means roughly 20%.
            </li>
            <li>
              Threshold: chosen on validation predictions to maximise recall subject to
              a precision floor, then stored with the model. It is not 0.5.
            </li>
          </ul>
        </Panel>

        <Panel title="Why the numbers are modest">
          <p className="text-sm leading-relaxed">
            Holdout PR-AUC is about 0.18–0.19 against an 11.3% base rate, and ROC-AUC
            about 0.63–0.64. That is what this dataset supports with encounter-level
            features: no labs beyond A1C and glucose, no vitals, no prior utilisation
            beyond counts.
          </p>
          <p className="mt-3 text-sm leading-relaxed text-ink-soft">
            Anyone quoting 0.74 on this project is quoting the pre-audit numbers that
            were computed on a 100-row sample. The measured evidence lives in the
            evaluation report and the generated model card.
          </p>
          <Link
            href="/models"
            className="mt-3 inline-block text-sm font-medium underline"
          >
            See the measured leaderboard
          </Link>
        </Panel>

        <Panel title="Limitations">
          <ul className="list-disc space-y-1.5 pl-4 text-sm text-ink-soft">
            <li>Retrospective, single US health system, 1999–2008.</li>
            <li>
              Readmission is recorded as any readmission within 30 days; planned
              readmissions are not distinguished from unplanned ones.
            </li>
            <li>
              Subgroup performance is reported only where the sample supports it.
              Measured equal-opportunity gaps are real, not rounding artefacts.
            </li>
            <li>
              No prospective validation, no clinical trial, no deployment in care.
            </li>
          </ul>
          <Link
            href="/fairness"
            className="mt-3 inline-block text-sm font-medium underline"
          >
            Review the subgroup evidence
          </Link>
        </Panel>

        <Panel title="Data handling">
          <p className="text-sm leading-relaxed">
            Scores are computed per request and the preprocessed features are kept in a
            short-lived cache so the explanation job can read them. Each prediction
            writes an audit record — timestamp, score, tier, model version and latency —
            to a local SQLite log; no patient identifiers are stored by this interface
            and no row is sent anywhere else.
          </p>
          <p className="mt-3 text-sm leading-relaxed text-ink-soft">
            This interface is not authenticated yet (a P1 item), so it must not be
            exposed to an untrusted network.
          </p>
        </Panel>
      </div>

      <Note>{ASSISTIVE_NOTE}</Note>
    </>
  );
}
