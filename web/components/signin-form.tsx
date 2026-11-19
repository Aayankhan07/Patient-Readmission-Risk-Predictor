"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";

const ERRORS: Record<string, string> = {
  "invalid-state": "The sign-in response did not match this session. Try again.",
  "discovery-failed": "The identity provider's discovery document could not be read.",
  "discovery-unreachable": "The identity provider could not be reached.",
  "token-exchange-failed": "The identity provider rejected the code exchange.",
  "token-endpoint-unreachable": "The token endpoint could not be reached.",
  "no-token-returned": "The identity provider returned no token.",
  "oidc-not-configured": "OIDC is not configured on this deployment.",
};

export function SignInForm({ ssoEnabled }: { ssoEnabled: boolean }) {
  const router = useRouter();
  const params = useSearchParams();
  const [token, setToken] = useState("");
  const [error, setError] = useState<string | null>(
    ERRORS[params.get("error") ?? ""] ?? null,
  );
  const [pending, setPending] = useState(false);

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setPending(true);
    setError(null);
    try {
      const response = await fetch("/api/session", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ token }),
      });
      const payload = (await response.json()) as { error?: string };
      if (!response.ok) {
        setError(payload.error ?? "Sign-in failed.");
        return;
      }
      router.replace(params.get("next") ?? "/score");
      router.refresh();
    } catch {
      setError("Sign-in request failed.");
    } finally {
      setPending(false);
    }
  }

  return (
    <div className="panel max-w-md p-6">
      <h1 className="text-2xl font-semibold">Sign in</h1>
      <p className="mt-2 text-sm leading-relaxed text-ink-soft">
        This deployment requires a clinician session. The token is stored in an
        httpOnly cookie and sent to the API as a bearer credential; it is never
        exposed to page scripts.
      </p>

      {ssoEnabled ? (
        <>
          <a
            className="btn-primary mt-5 inline-block"
            href={`/api/auth/login?next=${encodeURIComponent(params.get("next") ?? "/score")}`}
          >
            Sign in with your organization
          </a>
          <p className="mt-3 text-[11px] leading-relaxed text-ink-soft">
            Uses OpenID Connect authorization code with PKCE. The code exchange
            happens server-side.
          </p>
          <p className="my-4 border-t border-rule pt-4 text-[11px] uppercase tracking-wide text-ink-soft">
            or paste a token
          </p>
        </>
      ) : null}

      <form onSubmit={submit} className={ssoEnabled ? "" : "mt-5"}>
        <label className="field-label" htmlFor="token">
          Identity token (JWT)
        </label>
        <textarea
          id="token"
          className="field h-28 font-mono text-xs"
          value={token}
          onChange={(event) => setToken(event.target.value)}
          required
          spellCheck={false}
        />
        {error ? (
          <p role="alert" className="mt-3 text-sm text-amber">
            {error}
          </p>
        ) : null}
        <button type="submit" className="btn-primary mt-4" disabled={pending}>
          {pending ? "Signing in…" : "Sign in"}
        </button>
      </form>

      <p className="mt-4 text-[11px] leading-relaxed text-ink-soft">
        Local development runs with <code className="mx-1">AUTH_MODE=disabled</code>{" "}
        and does not require this page.
      </p>
    </div>
  );
}
