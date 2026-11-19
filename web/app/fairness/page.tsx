import { Note, PageHeader, Panel } from "@/components/page-header";
import type { FairnessResponse, SliceSummary } from "@/lib/contract";
import { ApiError, ApiUnreachableError, api } from "@/lib/server-api";

export const dynamic = "force-dynamic";

const SLICE_LABELS: Record<string, string> = {
  race: "Race",
  gender: "Gender",
  age: "Age band",
};

function percent(value: number | null | undefined, digits = 1): string {
  return typeof value === "number" ? `${(value * 100).toFixed(digits)}%` : "—";
}

function SliceTable({ slice }: { slice: SliceSummary }) {
  return (
    <Panel
      tag={SLICE_LABELS[slice.slice] ?? slice.slice}
      title={`Recall gap: ${
        typeof slice.equal_opportunity_gap === "number"
          ? slice.equal_opportunity_gap.toFixed(3)
          : "not computed"
      }`}
    >
      <div className="overflow-x-auto">
        <table className="table-base">
          <caption className="sr-only">
            Holdout subgroup metrics for {SLICE_LABELS[slice.slice] ?? slice.slice}
          </caption>
          <thead>
            <tr>
              <th scope="col">Group</th>
              <th scope="col">n</th>
              <th scope="col">Positives</th>
              <th scope="col">PR-AUC (95% CI)</th>
              <th scope="col">Recall</th>
              <th scope="col">Precision</th>
              <th scope="col">Specificity</th>
              <th scope="col">Evidence</th>
            </tr>
          </thead>
          <tbody>
            {/* Unreliable rows used opacity-60, which pushed the text to
                ~2.6:1 contrast; they are marked in the Evidence column instead
                so the numbers stay readable. */}
            {slice.groups.map((group) => (
              <tr key={group.group} className={group.reliable ? "" : "text-ink-soft"}>
                <td>{group.group}</td>
                <td className="tabular">{group.n.toLocaleString()}</td>
                <td className="tabular">{group.positives}</td>
                <td className="tabular">
                  {typeof group.pr_auc === "number" ? group.pr_auc.toFixed(3) : "—"}
                  {typeof group.pr_auc_low === "number" &&
                  typeof group.pr_auc_high === "number" ? (
                    <span className="text-ink-soft">
                      {" "}
                      ({group.pr_auc_low.toFixed(3)}–{group.pr_auc_high.toFixed(3)})
                    </span>
                  ) : null}
                </td>
                <td className="tabular">{percent(group.recall)}</td>
                <td className="tabular">{percent(group.precision)}</td>
                <td className="tabular">{percent(group.specificity)}</td>
                <td>
                  {group.reliable ? (
                    "reliable"
                  ) : (
                    <span className="text-ink-soft">too small to quote</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

export default async function FairnessPage() {
  let data: FairnessResponse | null = null;
  let error: string | null = null;

  try {
    data = await api.fairness();
  } catch (reason) {
    error =
      reason instanceof ApiUnreachableError
        ? "Can't reach the prediction service, so the fairness evidence is unavailable."
        : reason instanceof ApiError
          ? `The fairness evidence request failed (HTTP ${reason.status}).`
          : "The fairness evidence could not be loaded.";
  }

  return (
    <>
      <PageHeader eyebrow="Subgroup evidence & monitoring" title="Fairness & drift">
        Whether the served model behaves consistently across patient groups, read from
        the same evaluation report that generates the model card. A gap is a finding to
        investigate, not a verdict on clinical use.
      </PageHeader>

      {error ? (
        <Panel>
          <p role="alert" className="text-sm">
            {error}
          </p>
        </Panel>
      ) : null}

      {data ? (
        <>
          <div className="mb-5 flex flex-wrap gap-x-6 gap-y-1 text-xs text-ink-soft">
            <span>
              Model: <strong className="font-medium text-ink">{data.model}</strong>
            </span>
            {data.run_id ? (
              <span className="tabular">run {data.run_id.slice(0, 8)}</span>
            ) : null}
            <span>
              Holdout:{" "}
              <strong className="font-medium text-ink">
                {data.holdout_n?.toLocaleString() ?? "—"}
              </strong>{" "}
              encounters
            </span>
            <span>Source: {data.report_path}</span>
            {data.generated_at ? <span>Generated {data.generated_at}</span> : null}
          </div>

          <div className="space-y-5">
            {data.slices.map((slice) => (
              <SliceTable key={slice.slice} slice={slice} />
            ))}
          </div>

          <Panel tag="Caveats" className="mt-5">
            <ul className="list-disc space-y-1.5 pl-4 text-sm text-ink-soft">
              {data.caveats.map((caveat) => (
                <li key={caveat}>{caveat}</li>
              ))}
            </ul>
          </Panel>
        </>
      ) : null}

      <Panel tag="Monitoring" title="Data drift" className="mt-5">
        <p className="text-sm leading-relaxed">
          Drift monitoring is not implemented yet. There is no scheduled report, no
          reference window comparison and no alerting, so this page shows no drift
          metric rather than a placeholder chart.
        </p>
        <p className="mt-2 text-sm text-ink-soft">
          The previous dashboard rendered <code>dashboard/drift_report.html</code>, a
          file that was never produced by any scheduled job. Building this is a P2 item:
          a reference snapshot, a drift metric with a threshold, and a recorded run
          history.
        </p>
      </Panel>

      <Note>
        These numbers are read from the P0 evaluation report, not recomputed in the
        browser. If a subgroup is absent from a slice, the cohort had no reliable rows
        for it — that is not evidence of fairness.
      </Note>
    </>
  );
}
