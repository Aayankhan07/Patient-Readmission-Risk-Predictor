import { NextResponse } from "next/server";

import { ApiError, ApiUnreachableError, api } from "@/lib/server-api";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "Request body must be JSON." }, { status: 400 });
  }

  try {
    const prediction = await api.predict(body);
    return NextResponse.json(prediction, {
      headers: { "cache-control": "no-store" },
    });
  } catch (error) {
    if (error instanceof ApiUnreachableError) {
      return NextResponse.json({ error: error.message }, { status: 503 });
    }
    if (error instanceof ApiError) {
      return NextResponse.json({ error: error.message }, { status: error.status });
    }
    throw error;
  }
}
