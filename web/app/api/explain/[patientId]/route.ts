import { NextResponse } from "next/server";

import { api } from "@/lib/server-api";

export const dynamic = "force-dynamic";

export async function GET(
  _request: Request,
  { params }: { params: Promise<{ patientId: string }> },
) {
  const { patientId } = await params;
  const result = await api.explain(patientId);
  return NextResponse.json(result, { headers: { "cache-control": "no-store" } });
}
