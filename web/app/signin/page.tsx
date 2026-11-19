import { Suspense } from "react";

import { SignInForm } from "@/components/signin-form";

export const dynamic = "force-dynamic";

export default function SignInPage() {
  const ssoEnabled = Boolean(process.env.OIDC_ISSUER && process.env.OIDC_CLIENT_ID);

  return (
    <Suspense fallback={<p className="text-sm text-ink-soft">Loading…</p>}>
      <SignInForm ssoEnabled={ssoEnabled} />
    </Suspense>
  );
}
