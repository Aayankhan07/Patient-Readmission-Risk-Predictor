/**
 * Bulk scoring, server-side.
 *
 * Parsing and per-row validation still happen here (the browser must not be
 * the validator), but scoring is now a single call to `POST /predict/batch`.
 * That endpoint does the vectorised preprocessing the web server used to fan
 * out by hand.
 */
import {
  REQUIRED_COLUMNS,
  parseCsv,
  validateRow,
  type CsvProblem,
} from "./csv";
import type {
  BulkInvalidRow,
  BulkResponse,
  BulkRowResult,
} from "./bulk-types";
import { ApiError, ApiUnreachableError, api } from "./server-api";

export const MAX_ROWS = 1000;

export class BulkInputError extends Error {
  constructor(
    message: string,
    readonly missingColumns: string[] = [],
  ) {
    super(message);
    this.name = "BulkInputError";
  }
}

function csvEscape(value: string | number | null): string {
  const text = value === null ? "" : String(value);
  return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function buildCsv(results: BulkRowResult[]): string {
  const header = [
    "line",
    ...REQUIRED_COLUMNS,
    "risk_score",
    "risk_tier",
    "error",
  ];
  const lines = results.map((row) =>
    [
      row.line,
      ...REQUIRED_COLUMNS.map((column) => row.values[column] ?? ""),
      row.risk_score === null ? "" : row.risk_score.toFixed(6),
      row.risk_tier,
      row.error,
    ]
      .map(csvEscape)
      .join(","),
  );
  return [header.join(","), ...lines].join("\n");
}

export async function scoreCsv(text: string): Promise<BulkResponse> {
  const parsed = parseCsv(text);
  if (parsed.problems.length > 0 || parsed.rows.length === 0) {
    throw new BulkInputError("The file is empty or could not be parsed.");
  }

  const missingColumns = REQUIRED_COLUMNS.filter(
    (column) => !parsed.header.includes(column),
  );
  if (missingColumns.length > 0) {
    throw new BulkInputError(
      `Missing required columns: ${missingColumns.join(", ")}`,
      missingColumns,
    );
  }

  if (parsed.rows.length > MAX_ROWS) {
    throw new BulkInputError(
      `This file has ${parsed.rows.length} rows; the limit is ${MAX_ROWS}.`,
    );
  }

  const invalid: BulkInvalidRow[] = [];
  const scorable: { line: number; values: Record<string, string | number> }[] = [];

  parsed.rows.forEach((row, index) => {
    const check = validateRow(row);
    if (check.ok) {
      scorable.push({ line: index + 2, values: check.values });
    } else {
      invalid.push({
        line: index + 2,
        message: [
          check.missing.length > 0 ? `missing ${check.missing.join(", ")}` : "",
          check.invalid.length > 0 ? `invalid ${check.invalid.join("; ")}` : "",
        ]
          .filter(Boolean)
          .join("; "),
      });
    }
  });

  let batchResults: Awaited<ReturnType<typeof api.predictBatch>>["results"] = [];

  if (scorable.length > 0) {
    try {
      const batch = await api.predictBatch(scorable.map((row) => row.values));
      batchResults = batch.results;
    } catch (error) {
      const message =
        error instanceof ApiUnreachableError
          ? "prediction service unreachable"
          : error instanceof ApiError
            ? `batch rejected (HTTP ${error.status})`
            : "batch scoring failed";
      batchResults = scorable.map((_row, index) => ({
        index,
        patient_id: null,
        risk_score: null,
        risk_tier: null,
        error: message,
      }));
    }
  }

  const results: BulkRowResult[] = scorable.map((row, index) => {
    const match = batchResults.find((result) => result.index === index);
    return {
      line: row.line,
      values: row.values,
      risk_score: match?.risk_score ?? null,
      risk_tier: match?.risk_tier ?? null,
      error: match?.error ?? null,
    };
  });

  const summary = {
    total: parsed.rows.length,
    scored: results.filter((row) => row.risk_score !== null).length,
    failed: results.filter((row) => row.risk_score === null).length,
    invalid: invalid.length,
    low: results.filter((row) => row.risk_tier === "low").length,
    medium: results.filter((row) => row.risk_tier === "medium").length,
    high: results.filter((row) => row.risk_tier === "high").length,
  };

  return { summary, rows: results, invalid, csv: buildCsv(results) };
}

export type { CsvProblem };
