// Regenerate lib/schema.ts from the FastAPI OpenAPI document.
//
// The types are generated from the running contract, not hand-written, so a
// schema change breaks the web build instead of silently drifting.
//
//   PRRP_PYTHON=../venv/Scripts/python npm run sync:contract
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";

// Resolve before changing the child's cwd: a relative interpreter path such as
// ../venv/Scripts/python is relative to the directory this script is run from.
const python = process.env.PRRP_PYTHON
  ? resolve(process.env.PRRP_PYTHON)
  : "python";
const openapiPath = "openapi.json";

const document = execFileSync(
  python,
  [
    "-c",
    "import json; from api.main import app; print(json.dumps(app.openapi()))",
  ],
  { cwd: "..", encoding: "utf8" },
);

writeFileSync(openapiPath, document);
execFileSync("npx", ["openapi-typescript", openapiPath, "-o", "lib/schema.ts"], {
  stdio: "inherit",
  shell: true,
});
console.log(`Wrote ${openapiPath} and lib/schema.ts`);
