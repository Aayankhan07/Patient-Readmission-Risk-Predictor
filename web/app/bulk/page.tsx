import { BulkUploader } from "@/components/bulk-uploader";
import { PageHeader } from "@/components/page-header";
import { ASSISTIVE_NOTE } from "@/lib/risk";

export const dynamic = "force-dynamic";

export default function BulkPage() {
  return (
    <>
      <PageHeader eyebrow="Batch workflow" title="Bulk upload">
        Score a roster of patients at once, then review the distribution across risk
        bands and the rows that need attention. Validation runs on the server, and a
        single bad row does not discard the rest of the file.
      </PageHeader>
      <BulkUploader />
      <p className="mt-5 text-[11px] leading-relaxed text-ink-soft">{ASSISTIVE_NOTE}</p>
    </>
  );
}
