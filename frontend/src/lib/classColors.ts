import type { ClassName } from "./api";

export const CLASS_NAMES: ClassName[] = ["Normal", "Suspect", "Pathological"];

export const CLASS_COLOR: Record<ClassName, string> = {
  Normal: "var(--normal)",
  Suspect: "var(--suspect)",
  Pathological: "var(--pathological)",
};

/** Sensible decimal count for a feature given its value range. */
export function decimalsForRange(min: number, max: number): number {
  const span = Math.abs(max - min);
  if (span === 0) return 2;
  if (span >= 100) return 0;
  if (span >= 10) return 1;
  if (span >= 1) return 2;
  if (span >= 0.1) return 3;
  return 4;
}

/** Format a number with trailing-zero trimming at a max precision. */
export function fmt(value: number, decimals: number): string {
  if (!Number.isFinite(value)) return "—";
  const fixed = value.toFixed(decimals);
  return fixed.replace(/\.?0+$/, (m) => (m.includes(".") ? "" : m));
}
