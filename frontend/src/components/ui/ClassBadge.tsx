import type { ClassName } from "@/lib/api";
import { cn } from "@/lib/utils";

const CLASS_VAR: Record<ClassName, string> = {
  Normal: "var(--normal)",
  Suspect: "var(--suspect)",
  Pathological: "var(--pathological)",
};

interface ClassBadgeProps {
  label: ClassName;
  size?: "sm" | "md";
  className?: string;
}

/**
 * Identity badge for a fetal-health class. The only place semantic colors are
 * allowed — they encode class identity, never generic UI state.
 */
export function ClassBadge({ label, size = "md", className }: ClassBadgeProps) {
  const color = CLASS_VAR[label];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded border font-medium uppercase tracking-section",
        size === "sm" ? "px-1.5 py-0.5 text-[10px]" : "px-2 py-0.5 text-xs",
        className,
      )}
      style={{
        color,
        borderColor: `color-mix(in srgb, ${color} 45%, transparent)`,
        backgroundColor: `color-mix(in srgb, ${color} 12%, transparent)`,
      }}
    >
      <span
        className="inline-block rounded-full"
        style={{ width: 6, height: 6, backgroundColor: color }}
      />
      {label}
    </span>
  );
}
