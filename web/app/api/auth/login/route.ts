import { NextResponse, type NextRequest } from "next/server";

/**
 * OIDC authorization-code login with PKCE (P2b item 26).
 *
 * Requires OIDC_ISSUER and OIDC_CLIENT_ID. Discovery supplies the endpoints, so
 * no provider-specific URL is hard-coded. The verifier and state live in
 * short-lived httpOnly cookies; nothing secret reaches the browser's JS.
 */
const PKCE_COOKIE = "prrp_pkce";
const STATE_COOKIE = "prrp_oidc_state";
const NEXT_COOKIE = "prrp_oidc_next";

function base64url(bytes: Uint8Array): string {
  return Buffer.from(bytes).toString("base64url");
}

function randomToken(): string {
  return base64url(crypto.getRandomValues(new Uint8Array(32)));
}

async function challengeFor(verifier: string): Promise<string> {
  const digest = await crypto.subtle.digest(
    "SHA-256",
    new TextEncoder().encode(verifier),
  );
  return base64url(new Uint8Array(digest));
}

export async function GET(request: NextRequest) {
  const issuer = process.env.OIDC_ISSUER;
  const clientId = process.env.OIDC_CLIENT_ID;

  if (!issuer || !clientId) {
    return NextResponse.json(
      {
        error:
          "OIDC is not configured. Set OIDC_ISSUER and OIDC_CLIENT_ID, or paste a token instead.",
      },
      { status: 501 },
    );
  }

  let authorizationEndpoint: string;
  try {
    const discovery = await fetch(
      `${issuer.replace(/\/$/, "")}/.well-known/openid-configuration`,
      {
        cache: "no-store",
        signal: AbortSignal.timeout(5_000),
      },
    );
    if (!discovery.ok) {
      return NextResponse.json(
        { error: `OIDC discovery failed (HTTP ${discovery.status}).` },
        { status: 502 },
      );
    }
    const config = (await discovery.json()) as { authorization_endpoint?: string };
    if (!config.authorization_endpoint) {
      return NextResponse.json(
        { error: "OIDC discovery did not publish an authorization endpoint." },
        { status: 502 },
      );
    }
    authorizationEndpoint = config.authorization_endpoint;
  } catch {
    return NextResponse.json(
      { error: "OIDC discovery is unreachable." },
      { status: 502 },
    );
  }

  const verifier = randomToken();
  const state = randomToken();
  const next = request.nextUrl.searchParams.get("next") ?? "/score";
  const redirectUri = `${request.nextUrl.origin}/api/auth/callback`;

  const authorize = new URL(authorizationEndpoint);
  authorize.searchParams.set("response_type", "code");
  authorize.searchParams.set("client_id", clientId);
  authorize.searchParams.set("redirect_uri", redirectUri);
  authorize.searchParams.set("scope", "openid profile email");
  authorize.searchParams.set("state", state);
  authorize.searchParams.set("code_challenge", await challengeFor(verifier));
  authorize.searchParams.set("code_challenge_method", "S256");

  const response = NextResponse.redirect(authorize.toString());
  const secure = process.env.NODE_ENV === "production";
  const cookieOptions = {
    httpOnly: true,
    sameSite: "lax" as const,
    secure,
    path: "/",
    maxAge: 600,
  };
  response.cookies.set(PKCE_COOKIE, verifier, cookieOptions);
  response.cookies.set(STATE_COOKIE, state, cookieOptions);
  response.cookies.set(NEXT_COOKIE, next, cookieOptions);
  return response;
}
