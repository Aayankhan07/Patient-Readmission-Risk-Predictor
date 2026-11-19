"""Renders ``docs/API_DOCUMENTATION.md`` from the live FastAPI schema.

Hand-written API docs drift; the OpenAPI schema cannot. This reads the app's own
schema (no server needed) and writes the reference, so a new endpoint or a changed
field shows up in the docs with the code.

    python -m scripts.render_api_docs
    python -m scripts.render_api_docs --check   # non-zero exit if the file is stale
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from api.main import app

DOC_PATH = Path("docs/API_DOCUMENTATION.md")

METHOD_ORDER = ["get", "post", "put", "patch", "delete"]

INTRO = """# API reference

Generated from the live FastAPI schema by `python -m scripts.render_api_docs`.
Do not edit by hand: change the route or the Pydantic model, then regenerate.
`--check` fails when this file is out of date, and CI runs it.

- Base URL: `http://localhost:8000` (the frontend proxies it server-side)
- Auth: bearer JWT unless `AUTH_MODE=disabled`. Clinical endpoints require a
  `clinician` role; `GET /health/live` stays open for the orchestrator.
- Every response that depends on the model carries `model_version`, so a score
  can be traced to a registry version.
"""


def _resolve(schema: dict, node: dict) -> dict:
    """Follows a local ``$ref`` so component schemas can be described by field."""
    if "$ref" not in node:
        return node
    name = node["$ref"].rsplit("/", 1)[-1]
    return schema.get("components", {}).get("schemas", {}).get(name, {})


def _type_of(node: dict) -> str:
    if "$ref" in node:
        return f"`{node['$ref'].rsplit('/', 1)[-1]}`"
    if "anyOf" in node:
        return " or ".join(_type_of(option) for option in node["anyOf"])
    kind = node.get("type", "any")
    if kind == "array":
        return f"array of {_type_of(node.get('items', {}))}"
    return f"`{kind}`"


def describe_schema(schema: dict, name: str) -> list[str]:
    """Renders one component schema as a markdown field table."""
    model = schema["components"]["schemas"].get(name)
    if model is None:
        return []

    lines = [f"#### `{name}`", "", "| Field | Type | Required | Notes |", "| :--- | :--- | :--- | :--- |"]
    required = set(model.get("required", []))
    for field, node in model.get("properties", {}).items():
        notes = (node.get("description") or "").replace("\n", " ").strip()
        default = node.get("default")
        if default is not None:
            notes = f"{notes} Default: `{default}`.".strip()
        lines.append(
            f"| `{field}` | {_type_of(node)} | "
            f"{'yes' if field in required else 'no'} | {notes or '—'} |",
        )
    lines.append("")
    return lines


def render() -> str:
    schema = app.openapi()
    paths = schema.get("paths", {})
    lines = [INTRO]
    used_schemas: list[str] = []

    for path, operations in sorted(paths.items()):
        for method in METHOD_ORDER:
            operation = operations.get(method)
            if operation is None:
                continue

            summary = operation.get("summary") or operation.get("operationId") or ""
            lines.append(f"## `{method.upper()} {path}`")
            lines.append("")
            if summary:
                lines.append(summary)
                lines.append("")

            description = (operation.get("description") or "").strip()
            if description:
                lines.append(description)
                lines.append("")

            if operation.get("security"):
                lines.append("Requires a bearer token with the clinician role.")
                lines.append("")

            parameters = operation.get("parameters", [])
            if parameters:
                lines.append("| Parameter | In | Type | Required | Notes |")
                lines.append("| :--- | :--- | :--- | :--- | :--- |")
                for parameter in parameters:
                    lines.append(
                        f"| `{parameter['name']}` | {parameter['in']} | "
                        f"{_type_of(parameter.get('schema', {}))} | "
                        f"{'yes' if parameter.get('required') else 'no'} | "
                        f"{(parameter.get('description') or '—')} |",
                    )
                lines.append("")

            body = operation.get("requestBody")
            if body:
                content = body.get("content", {}).get("application/json", {})
                ref = content.get("schema", {}).get("$ref")
                if ref:
                    name = ref.rsplit("/", 1)[-1]
                    lines.append(f"Request body: `{name}`.")
                    lines.append("")
                    used_schemas.append(name)

            responses = operation.get("responses", {})
            lines.append("| Status | Meaning | Body |")
            lines.append("| :--- | :--- | :--- |")
            for status, response in sorted(responses.items()):
                content = response.get("content", {}).get("application/json", {})
                ref = content.get("schema", {}).get("$ref")
                body_name = ref.rsplit("/", 1)[-1] if ref else "—"
                if ref:
                    used_schemas.append(body_name)
                lines.append(
                    f"| `{status}` | {response.get('description', '—')} | "
                    f"{f'`{body_name}`' if ref else '—'} |",
                )
            lines.append("")

    if used_schemas:
        lines.append("## Schemas")
        lines.append("")
        for name in dict.fromkeys(used_schemas):
            lines.extend(describe_schema(schema, name))

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero when the committed document differs from the schema.",
    )
    args = parser.parse_args()

    rendered = render()
    if args.check:
        current = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.exists() else ""
        if current != rendered:
            print(f"{DOC_PATH} is out of date; run python -m scripts.render_api_docs")
            return 1
        print(f"{DOC_PATH} matches the schema")
        return 0

    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(rendered, encoding="utf-8")
    print(f"Wrote {DOC_PATH} ({len(rendered.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
