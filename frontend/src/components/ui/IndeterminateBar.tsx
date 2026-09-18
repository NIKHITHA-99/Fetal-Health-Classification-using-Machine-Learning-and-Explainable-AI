import { cn } from "@/lib/utils";

/** 2px indeterminate progress bar shown while a request is in flight. */
export function IndeterminateBar({ active, className }: { active: boolean; className?: string }) {
  return (
    <div
      className={cn(
        "relative h-0.5 w-full overflow-hidden",
        active ? "opacity-100" : "opacity-0",
        className,
      )}
      aria-hidden={!active}
    >
      <div
        className="absolute inset-y-0 w-1/3 rounded-full"
        style={{
          backgroundColor: "var(--accent)",
          animation: active ? "indeterminate 1s ease-in-out infinite" : "none",
        }}
      />
    </div>
  );
}
