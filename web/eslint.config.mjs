import next from "eslint-config-next";

const config = [
  ...next,
  {
    rules: {
      // Every page is a server component that renders an error state when the
      // API is unreachable, which is deliberately a try/catch around JSX. The
      // React Compiler's error-boundaries rule is experimental and flags that
      // pattern wholesale, so it is off here rather than restructuring pages.
      "react-hooks/error-boundaries": "off",
    },
  },
  {
    ignores: [
      ".next/**",
      "node_modules/**",
      "next-env.d.ts",
      "playwright-report/**",
      "test-results/**",
    ],
  },
];

export default config;
