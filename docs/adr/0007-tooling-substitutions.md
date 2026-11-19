# ADR 0007 — Tooling substitutions versus the original plan

**Status:** accepted

## Context

`PROJECT_REVIEW.md` §10 named specific tools while the work was a proposal. Some
of those choices were made before the frontend existed, and a few would now add a
dependency (or a dependency on a tool whose output was itself deleted as
unreliable evidence in P0). This ADR records every place the implementation
deviates from that wording, so the plan and the code cannot disagree silently.

## Decisions

1. **Charts: custom components instead of `recharts`/`visx`.** The two chart
   types are a ranked feature-contribution bar list and a tier scale. Both are
   driven directly by API payloads and are ~60 lines of SVG/HTML. Adding a chart
   library would add a dependency, a bundle cost and a second data-shaping layer
   for two shapes, and would make "no client-side re-derivation of metrics"
   harder to keep true.
2. **UI kit: hand-written Tailwind components instead of shadcn/ui.** shadcn
   copies component source into the repo, so it buys consistency of *patterns*,
   not code. Six pages with a panel, a field, a table and a button do not need
   it; `lib/risk.ts` already provides the one shared presentation module the plan
   asked for. Revisit if a design system becomes a requirement.
3. **Drift: owned PSI/calibration monitor instead of Evidently.** P0 deleted
   `dashboard/drift_report.html` because no job produced it. Evidently produces
   exactly that artifact; the project instead computes PSI per clinical feature
   and a predicted-versus-observed calibration gap from the audit store, writes
   JSON, and has a CI workflow that fails when a retrain is recommended. The
   output is diffable and testable, which the HTML was not.
4. **Cross-validation: 5 grouped folds, one repeat.** The plan allowed "nested CV
   or repeated stratified CV". Patient-grouped folds are the constraint that
   matters (ADR 0001); repeats would multiply runtime without changing a decision
   that the fairness gate and bootstrap CIs already bound.
5. **DVC remote: local store, documented swap.** The plan wanted a configured
   remote and `dvc push`. `dvc remote add -d localstore ../.dvcstore` makes push
   real and verifiable without cloud credentials; a deployment replaces the URL
   with `s3://` or `gs://` and re-pushes.
6. **Docs: generated, not hand-written.** `docs/API_DOCUMENTATION.md` is rendered
   from the OpenAPI schema (`scripts/render_api_docs.py`) and checked in CI, so
   the tooling substitution cannot reintroduce documentation drift.

## Consequences

- `web/package.json` has no chart or UI-kit dependency; the dependency surface is
  Next, React and Tailwind.
- If a designer or a larger page count arrives, items 1 and 2 become a normal
  migration with no API change; the acceptance criteria (no client-side business
  logic, API-sourced numbers) stay the same.
- The plan's original tool names remain visible in §10 as the proposal that was
  made; this ADR is the record of what was built instead and why.
