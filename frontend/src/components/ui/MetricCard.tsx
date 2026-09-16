import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { AnimatedNumber } from "./AnimatedNumber";
import { SectionHeader } from "./SectionHeader";

interface MetricCardProps {
  label: string;
  /** Numeric values get a count-up on change; strings render as-is. */
  value: number | string;
  decimals?: number;
  unit?: string;
  /** Multiplier for numeric display (e.g. 100 for a percentage). */
  scale?: number;
  hint?: ReactNode;
  className?: string;
}

/** Card: 1px border, 6px radius, no shadow. Value in JetBrains Mono. */
export function MetricCard({
  label,
  value,
  decimals = 0,
  unit,
  scale = 1,
  hint,
  className,
}: MetricCardProps) {
  return (
    <div
      className={cn(
        "rounded-lg border border-border bg-surface p-4 flex flex-col gap-2",
        className,
      )}
    >
      <SectionHeader>{label}</SectionHeader>
      <div className="flex items-baseline gap-1.5">
        <span className="text-2xl font-semibold text-text tabular">
          {typeof value === "number" ? (
            <AnimatedNumber value={value} decimals={decimals} scale={scale} />
          ) : (
            value
          )}
        </span>
        {unit ? <span className="text-xs text-text-muted tabular">{unit}</span> : null}
      </div>
      {hint ? <div className="text-xs text-text-muted">{hint}</div> : null}
    </div>
  );
}
