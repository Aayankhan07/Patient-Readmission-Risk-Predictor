import { PageHeader } from "@/components/page-header";
import { ScoreForm } from "@/components/score-form";
import { ServiceStatus } from "@/components/service-status";

export const dynamic = "force-dynamic";

export default function ScorePage() {
  return (
    <>
      <PageHeader eyebrow="Single patient assessment" title="Score patient">
        Estimate 30-day readmission risk for one diabetic inpatient before
        discharge. You get a calibrated probability, the tool&apos;s risk band, and
        the factors behind the score — plus a what-if view for discharge
        planning conversations.
      </PageHeader>
      <div className="mb-5">
        <ServiceStatus />
      </div>
      <ScoreForm />
    </>
  );
}
