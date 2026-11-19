/**
 * CSV parsing and row validation for the bulk page.
 *
 * This lives server-side (used by `app/api/bulk/route.ts`): a client-side
 * validator would disappear with the component and could be bypassed.
 */

export type CsvRow = Record<string, string>;
export type CsvProblem = { line: number; message: string };

export interface ParsedCsv {
  header: string[];
  rows: CsvRow[];
  problems: CsvProblem[];
}

/** Parses RFC 4180 CSV text, including quoted fields with embedded commas. */
export function parseCsv(text: string): ParsedCsv {
  const records: string[][] = [];
  let field = "";
  let record: string[] = [];
  let inQuotes = false;

  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];

    if (inQuotes) {
      if (char === '"') {
        if (text[index + 1] === '"') {
          field += '"';
          index += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += char;
      }
      continue;
    }

    if (char === '"') {
      inQuotes = true;
    } else if (char === ",") {
      record.push(field);
      field = "";
    } else if (char === "\n") {
      record.push(field);
      records.push(record);
      record = [];
      field = "";
    } else if (char !== "\r") {
      field += char;
    }
  }

  if (field.length > 0 || record.length > 0) {
    record.push(field);
    records.push(record);
  }

  const nonEmpty = records.filter((row) => row.some((cell) => cell.trim() !== ""));
  if (nonEmpty.length === 0) {
    return { header: [], rows: [], problems: [{ line: 0, message: "File is empty." }] };
  }

  const [headerRow, ...dataRows] = nonEmpty;
  const header = headerRow.map((cell) => cell.trim());
  const rows = dataRows.map((cells) => {
    const row: CsvRow = {};
    header.forEach((name, index) => {
      row[name] = (cells[index] ?? "").trim();
    });
    return row;
  });

  return { header, rows, problems: [] };
}

export const REQUIRED_COLUMNS = [
  "age",
  "time_in_hospital",
  "num_procedures",
  "num_medications",
  "number_diagnoses",
  "A1Cresult",
  "insulin",
  "diabetesMed",
] as const;

const INTEGER_FIELDS = [
  "time_in_hospital",
  "num_procedures",
  "num_medications",
  "number_diagnoses",
] as const;

const NUMERIC_RANGES: Record<(typeof INTEGER_FIELDS)[number], [number, number]> = {
  time_in_hospital: [1, 14],
  num_procedures: [0, 6],
  num_medications: [1, 81],
  number_diagnoses: [1, 16],
};

export type RowCheck =
  | { ok: true; values: Record<string, string | number> }
  | { ok: false; missing: string[]; invalid: string[] };

/** Validates one CSV row against the columns `/predict` requires. */
export function validateRow(row: CsvRow): RowCheck {
  const missing = REQUIRED_COLUMNS.filter((column) => !row[column]);
  if (missing.length > 0) {
    return { ok: false, missing: [...missing], invalid: [] };
  }

  const values: Record<string, string | number> = {};
  const invalid: string[] = [];

  for (const key of REQUIRED_COLUMNS) {
    if (!INTEGER_FIELDS.includes(key as (typeof INTEGER_FIELDS)[number])) {
      values[key] = row[key];
    }
  }

  for (const key of INTEGER_FIELDS) {
    const parsed = Number(row[key]);
    const [min, max] = NUMERIC_RANGES[key];
    if (
      !Number.isFinite(parsed) ||
      !Number.isInteger(parsed) ||
      parsed < min ||
      parsed > max
    ) {
      invalid.push(`${key} (expected an integer ${min}-${max})`);
      continue;
    }
    values[key] = parsed;
  }

  return invalid.length > 0
    ? { ok: false, missing: [], invalid }
    : { ok: true, values };
}
