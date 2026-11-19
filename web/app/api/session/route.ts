import { NextResponse } from "next/server";

/**
 * Stores an identity-provider token in an httpOnly session cookie.
 *
 * The token is validated for shape and expiry here; the API is the authority on
 * signature, issuer and role, and rejects it on first use if it is not valid.
 * Keeping the cookie httpOnly means no script can read or leak it.
 */
function decodePayload(token: string): Record<string, unknown> | null {
  const parts = token.split(".");
  if (parts.length !== 3) return null;
  try {
    const json = Buffer.from(parts[1], "base64url").toString("utf8");
    return JSON.parse(json) as Record<string, unknown>;
  } catch {
    return null;
  }
}

export async function POST(request: Request) {
  const body = (await request.json().catch(() => ({}))) as { token?: string };
  const token = body.token?.trim();

  if (!token) {
    return NextResponse.json({ error: "Paste a token to sign in." }, { status: 400 });
  }

  const payload = decodePayload(token);
  if (!payload) {
    return NextResponse.json(
      { error: "That does not look like a JWT." },
      { status: 400 },
    );
  }

  const exp = typeof payload.exp === "number" ? payload.exp : null;
  if (exp !== null && exp * 1000 <= Date.now()) {
    return NextResponse.json({ error: "That token has expired." }, { status: 400 });
  }

  const maxAge = exp ? Math.max(60, exp - Math.floor(Date.now() / 1000)) : 3600;
  const response = NextResponse.json({ ok: true, subject: payload.sub ?? null });
  response.cookies.set("prrp_token", token, {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge,
  });
  return response;
}

export async function DELETE() {
  const response = NextResponse.json({ ok: true });
  response.cookies.set("prrp_token", "", { path: "/", maxAge: 0 });
  return response;
}
