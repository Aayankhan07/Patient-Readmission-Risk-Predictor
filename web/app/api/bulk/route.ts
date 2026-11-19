import { NextResponse } from "next/server";

import { BulkInputError, scoreCsv } from "@/lib/bulk";

export const dynamic = "force-dynamic";
export const maxDuration = 120;

const MAX_BYTES = 5_000_000;

export async function POST(request: Request) {
  const form = await request.formData().catch(() => null);
  const file = form?.get("file");

  if (!(file instanceof File)) {
    return NextResponse.json(
      { error: "Attach a CSV file in the `file` field." },
      { status: 400 },
    );
  }
  if (file.size === 0) {
    return NextResponse.json({ error: "The file is empty." }, { status: 400 });
  }
  if (file.size > MAX_BYTES) {
    return NextResponse.json(
      { error: "File is larger than 5 MB. Split it and upload again." },
      { status: 413 },
    );
  }

  try {
    const result = await scoreCsv(await file.text());
    return NextResponse.json(result, {
      headers: { "cache-control": "no-store" },
    });
  } catch (error) {
    if (error instanceof BulkInputError) {
      return NextResponse.json(
        { error: error.message, missingColumns: error.missingColumns },
        { status: 400 },
      );
    }
    throw error;
  }
}
