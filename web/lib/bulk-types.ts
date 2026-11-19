export interface BulkRowResult {
  line: number;
  values: Record<string, string | number>;
  risk_score: number | null;
  risk_tier: string | null;
  error: string | null;
}

export interface BulkInvalidRow {
  line: number;
  message: string;
}

export interface BulkSummary {
  total: number;
  scored: number;
  failed: number;
  invalid: number;
  low: number;
  medium: number;
  high: number;
}

export interface BulkResponse {
  summary: BulkSummary;
  rows: BulkRowResult[];
  invalid: BulkInvalidRow[];
  csv: string;
}

export interface BulkFailure {
  error: string;
  missingColumns?: string[];
}
