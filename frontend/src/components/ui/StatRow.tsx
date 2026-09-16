import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

interface StatRowProps {
  label: ReactNode;
  value: ReactNode;
  /** Render the value monospaced (default true — it is almost always a number). */
  mono?: boolean;
  className?: string;
}

/** A dense label/value row for stat lists. */
export function StatRow({ label, value, mono = true, className }: StatRowProps) {
  return (
    <div
      className={cn(
        "flex items-center justify-between gap-4 py-1.5 border-b border-border last:border-b-0",
        className,
      )}
    >
      <span className="text-xs text-text-muted">{label}</span>
      <span className={cn("text-text text-[13px]", mono && "tabular")}>{value}</span>
    </div>
  );
}
