import type { ClassName } from "@/lib/api";
import { CLASS_COLOR } from "@/lib/classColors";
import { AnimatedNumber } from "@/components/ui/AnimatedNumber";

interface ClassBadgeBannerProps {
  label: ClassName | null;
  confidence: number | null;
}

/** Full-width, 72px, 1px border + 8% tint in the semantic color. 200ms transition. */
export function ClassBadgeBanner({ label, confidence }: ClassBadgeBannerProps) {
  const color = label ? CLASS_COLOR[label] : "var(--border)";
  return (
    <div
      className="flex h-[72px] w-full flex-col items-center justify-center rounded-lg border transition-colors duration-200 ease-out-clinical"
      style={{
        borderColor: color,
        backgroundColor: label
          ? `color-mix(in srgb, ${color} 8%, transparent)`
          : "var(--surface)",
      }}
    >
      <span
        className="text-[20px] font-semibold tracking-tightheading transition-colors duration-200 ease-out-clinical"
        style={{ color: label ? color : "var(--text-muted)" }}
      >
        {label ?? "Awaiting input"}
      </span>
      <span className="text-[13px] text-text-muted tabular">
        {confidence != null ? (
          <>
            <AnimatedNumber value={confidence} decimals={1} scale={100} /> % confidence
          </>
        ) : (
          "—"
        )}
      </span>
    </div>
  );
}
