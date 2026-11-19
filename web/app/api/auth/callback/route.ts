import { NextResponse, type NextRequest } from "next/server";

/**
 * OIDC callback: exchanges the authorization code (PKCE) for an ID token and
 * stores it in the same httpOnly cookie the rest of the app already uses.
 *
 * The exchange happens server-side, so a confidential client's secret never
 * reaches the browser. The token is not validated here beyond a shape and expiry
 * check: FastAPI verifies the signature against the same issuer's JWKS, which is
 * the authority on whether the token is real.
 */
const PKCE_COOKIE = "prrp_pkce";
const STATE_COOKIE = "prrp_oidc_state";
const NEXT_COOKIE = "prrp_oidc_next";

function signInRedirect(origin: string, error: string) {
  const url = new URL("/signin", origin);
  url.searchParams.set("error", error);
  return NextResponse.redirect(url);
}

export async function GET(request: NextRequest) {
  const issuer = process.env.OIDC_ISSUER;
  const clientId = process.env.OIDC_CLIENT_ID;
  const expectedState = request.cookies.get(STATE_COOKIE)?.value;
  const verifier = request.cookies.get(PKCE_COOKIE)?.value;
  const next = request.cookies.get(NEXT_COOKIE)?.value ?? "/score";

  const error = request.nextUrl.searchParams.get("error");
  if (error) {
    return NextResponse.redirect(
      new URL(`/signin?error=${encodeURIComponent(error)}`, request.nextUrl.origin),
    );
  }

  const code = request.nextUrl.searchParams.get("code");
  const state = request.nextUrl.searchParams.get("state");

  if (!issuer || !clientId) {
    return NextResponse.redirect(
      new URL("/signin?error=oidc-not-configured", request.nextUrl.origin),
    );
  }
  if (!code || !state || !expectedState || state !== expectedState || !verifier) {
    return signInRedirect(request.nextUrl.origin, "invalid-state");
  }

  let tokenEndpoint: string;
  try {
    const discovery = await fetch(
      `${issuer.replace(/\/$/, "")}/.well-known/openid-configuration`,
      { cache: "no-store", signal: AbortSignal.timeout(5_000) },
    );
    const config = (await discovery.json()) as { token_endpoint?: string };
    if (!discovery.ok || !config.token_endpoint) {
      return signInRedirect(request.nextUrl.origin, "discovery-failed");
    }
    tokenEndpoint = config.token_endpoint;
  } catch {
    return signInRedirect(request.nextUrl.origin, "discovery-unreachable");
  }

  const body = new URLSearchParams({
    grant_type: "authorization_code",
    code,
    redirect_uri: `${request.nextUrl.origin}/api/auth/callback`,
    client_id: clientId,
    code_verifier: verifier,
  });
  if (process.env.OIDC_CLIENT_SECRET) {
    body.set("client_secret", process.env.OIDC_CLIENT_SECRET);
  }

  let payload: { id_token?: string; access_token?: string; expires_in?: number };
  try {
    const tokenResponse = await fetch(tokenEndpoint, {
      method: "POST",
      headers: { "content-type": "application/x-www-form-urlencoded" },
      body,
      cache: "no-store",
      signal: AbortSignal.timeout(10_000),
    });
    if (!tokenResponse.ok) {
      return signInRedirect(request.nextUrl.origin, "token-exchange-failed");
    }
    payload = (await tokenResponse.json()) as typeof payload;
  } catch {
    return signInRedirect(request.nextUrl.origin, "token-endpoint-unreachable");
  }

  const token = payload.id_token ?? payload.access_token;
  if (!token) {
    return signInRedirect(request.nextUrl.origin, "no-token-returned");
  }

  const response = NextResponse.redirect(new URL(next, request.nextUrl.origin));
  const secure = process.env.NODE_ENV === "production";
  response.cookies.set("prrp_token", token, {
    httpOnly: true,
    sameSite: "lax",
    secure,
    path: "/",
    maxAge: payload.expires_in ?? 3600,
  });
  for (const name of [PKCE_COOKIE, STATE_COOKIE, NEXT_COOKIE]) {
    response.cookies.set(name, "", { path: "/", maxAge: 0 });
  }
  return response;
}
