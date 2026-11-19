import { describe, expect, it } from "vitest";

import { parseCsv, validateRow } from "@/lib/csv";

const HEADER =
  "age,time_in_hospital,num_procedures,num_medications,number_diagnoses,A1Cresult,insulin,diabetesMed";

describe("parseCsv", () => {
  it("parses a plain header and rows, ignoring CRLF", () => {
    const parsed = parseCsv(`${HEADER}\r\n[60-70),4,2,15,7,None,No,Yes\r\n`);
    expect(parsed.problems).toHaveLength(0);
    expect(parsed.header).toHaveLength(8);
    expect(parsed.rows).toHaveLength(1);
    expect(parsed.rows[0]["age"]).toBe("[60-70)");
  });

  it("handles quoted fields containing commas and escaped quotes", () => {
    const parsed = parseCsv(
      `age,time_in_hospital\n"[60-70)","3"\n"note, with comma","4"\n`,
    );
    expect(parsed.rows[0]["age"]).toBe("[60-70)");
    expect(parsed.rows[1]["age"]).toBe("note, with comma");
  });

  it("reports an empty file instead of returning zero rows", () => {
    const parsed = parseCsv("\n\n");
    expect(parsed.rows).toHaveLength(0);
    expect(parsed.problems[0].message).toBe("File is empty.");
  });
});

describe("validateRow", () => {
  const base = {
    age: "[60-70)",
    time_in_hospital: "4",
    num_procedures: "2",
    num_medications: "15",
    number_diagnoses: "7",
    A1Cresult: "None",
    insulin: "No",
    diabetesMed: "Yes",
  };

  it("accepts a complete, in-range row and coerces integers", () => {
    const result = validateRow(base);
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.values.time_in_hospital).toBe(4);
      expect(result.values.age).toBe("[60-70)");
    }
  });

  it("lists every missing required field", () => {
    const result = validateRow({ ...base, age: "", insulin: "" });
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.missing).toEqual(["age", "insulin"]);
    }
  });

  it("rejects non-integer and out-of-range numerics", () => {
    const result = validateRow({
      ...base,
      time_in_hospital: "0",
      num_medications: "many",
    });
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.invalid.join(" ")).toContain("time_in_hospital");
      expect(result.invalid.join(" ")).toContain("num_medications");
    }
  });
});
