import { NextResponse, type NextRequest } from "next/server";

/**
 * Session gate (P2b item 26).
 *
 * The API enforces bearer tokens; this middleware makes the browser experience
 * match. With `AUTH_REQUIRED=1` any page request without a session cookie is
 * redirected to `/signin`. Local development leaves it unset, because the API
 * runs with `AUTH_MODE=disabled` there and there is no token to obtain.
 */
export function middleware(request: NextRequest) {
  if (process.env.AUTH_REQUIRED !== "1") {
    return NextResponse.next();
  }

  const token = request.cookies.get("prrp_token")?.value;
  if (token) {
    return NextResponse.next();
  }

  const url = request.nextUrl.clone();
  url.pathname = "/signin";
  url.search = "";
  url.searchParams.set("next", request.nextUrl.pathname);
  return NextResponse.redirect(url);
}

export const config = {
  matcher: ["/((?!signin|api|_next/static|_next/image|favicon.ico).*)"],
};
