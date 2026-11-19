import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The browser never talks to FastAPI directly: server components and route
  // handlers proxy it, so PRRP_API_URL stays server-side.
  output: "standalone",
  poweredByHeader: false,
};

export default nextConfig;
