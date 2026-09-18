import type { BatchPrediction, CTGFeatures } from "./api";

export interface ParsedCsv {
  rows: CTGFeatures[];
  /** Header names that were present in the file. */
  headers: string[];
}

export class CsvValidationError extends Error {}

/** Split a single CSV line, tolerating simple double-quoted fields. */
function splitLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (ch === "," && !inQuotes) {
      out.push(cur);
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out.map((s) => s.trim());
}

/**
 * Parse CSV text into feature rows. Requires all `requiredFeatures` columns to be
 * present; extra columns (e.g. orig_index, fetal_health) are ignored. Throws
 * CsvValidationError naming any missing columns or non-numeric cells.
 */
export function parseFeatureCsv(text: string, requiredFeatures: string[]): ParsedCsv {
  const lines = text
    .replace(/\r\n/g, "\n")
    .split("\n")
    .filter((l) => l.trim().length > 0);
  if (lines.length < 2) {
    throw new CsvValidationError("CSV must have a header row and at least one data row.");
  }

  const headers = splitLine(lines[0]);
  const missing = requiredFeatures.filter((f) => !headers.includes(f));
  if (missing.length > 0) {
    throw new CsvValidationError(
      `Missing ${missing.length} required column${missing.length > 1 ? "s" : ""}: ${missing.join(", ")}`,
    );
  }

  const colIndex = new Map(headers.map((h, i) => [h, i]));
  const rows: CTGFeatures[] = [];
  for (let r = 1; r < lines.length; r++) {
    const cells = splitLine(lines[r]);
    const row: CTGFeatures = {};
    for (const f of requiredFeatures) {
      const raw = cells[colIndex.get(f)!];
      const num = Number(raw);
      if (raw === undefined || raw === "" || Number.isNaN(num)) {
        throw new CsvValidationError(
          `Row ${r + 1}, column "${f}": expected a number but got "${raw ?? ""}".`,
        );
      }
      row[f] = num;
    }
    rows.push(row);
  }

  if (rows.length > 500) {
    throw new CsvValidationError(`Too many rows: ${rows.length}. The batch limit is 500.`);
  }
  return { rows, headers };
}

/** Build a results CSV (feature columns + prediction) and trigger a download. */
export function downloadResultsCsv(
  rows: CTGFeatures[],
  predictions: BatchPrediction[],
  features: string[],
  classNames: string[],
  filename = "batch_results.csv",
): void {
  const header = [
    "row",
    ...features,
    "predicted_class",
    "predicted_label",
    "confidence",
    ...classNames.map((c) => `p_${c}`),
  ];
  const lines = [header.join(",")];
  predictions.forEach((p, i) => {
    const row = rows[i];
    const cells = [
      String(i + 1),
      ...features.map((f) => String(row[f])),
      String(p.predicted_class),
      p.predicted_label,
      p.confidence.toFixed(6),
      ...classNames.map((c) => (p.probabilities[c] ?? 0).toFixed(6)),
    ];
    lines.push(cells.join(","));
  });

  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
