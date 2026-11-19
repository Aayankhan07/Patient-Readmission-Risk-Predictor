"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";

function SignInForm() {
  const router = useRouter();
  const params = useSearchParams();
  const [token, setToken] = useState("");
  const [error, setError] = useState<string | null>(null);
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
    <form onSubmit={submit} className="panel max-w-md p-6">
      <h1 className="text-2xl font-semibold">Sign in</h1>
      <p className="mt-2 text-sm leading-relaxed text-ink-soft">
        This deployment requires a clinician token from your identity provider.
        The token is stored in an httpOnly cookie and sent to the API as a bearer
        credential; it is never exposed to page scripts.
      </p>
      <label className="field-label mt-4" htmlFor="token">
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
      <p className="mt-4 text-[11px] leading-relaxed text-ink-soft">
        A full OIDC authorization-code redirect is not implemented: this form
        accepts a token issued elsewhere. Local development runs with
        <code className="mx-1">AUTH_MODE=disabled</code> and does not show this
        page.
      </p>
    </form>
  );
}

export default function SignInPage() {
  return (
    <Suspense fallback={<p className="text-sm text-ink-soft">Loading…</p>}>
      <SignInForm />
    </Suspense>
  );
}
