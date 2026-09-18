import { Info, TriangleAlert } from "lucide-react";
import type { FeatureMeta } from "@/lib/api";
import { decimalsForRange, fmt } from "@/lib/classColors";
import { cn } from "@/lib/utils";
import { Slider } from "@/components/ui/Slider";
import { Tooltip } from "@/components/ui/Tooltip";

interface FeatureRowProps {
  meta: FeatureMeta;
  value: number;
  onChange: (value: number) => void;
}

export function FeatureRow({ meta, value, onChange }: FeatureRowProps) {
  const decimals = decimalsForRange(meta.min, meta.max);
  const step = (meta.max - meta.min) / 200 || 1;
  const outOfRange = value < meta.min || value > meta.max;
  const sliderValue = Math.min(Math.max(value, meta.min), meta.max);

  return (
    <div
      className={cn(
        "flex items-center gap-3 pl-2 pr-1 py-1 border-l-2",
        outOfRange ? "border-warning bg-warning/5" : "border-transparent",
      )}
      style={outOfRange ? { backgroundColor: "color-mix(in srgb, var(--warning) 7%, transparent)" } : undefined}
    >
      {/* Label + info */}
      <div className="flex items-center gap-1.5 w-[38%] min-w-0">
        <span className="truncate text-[13px] text-text" title={meta.label}>
          {meta.label}
        </span>
        <Tooltip content={meta.description}>
          <button type="button" className="shrink-0 text-text-muted hover:text-text" tabIndex={-1}>
            <Info size={12} strokeWidth={1.5} />
          </button>
        </Tooltip>
        {outOfRange ? (
          <Tooltip content="Value is outside the training distribution; the model was not trained on inputs this extreme.">
            <span className="shrink-0" style={{ color: "var(--warning)" }}>
              <TriangleAlert size={12} strokeWidth={1.5} />
            </span>
          </Tooltip>
        ) : null}
      </div>

      {/* Slider + bounds */}
      <div className="flex-1 flex flex-col justify-center gap-1">
        <Slider
          value={[sliderValue]}
          min={meta.min}
          max={meta.max}
          step={step}
          onValueChange={(v) => onChange(v[0])}
          aria-label={meta.label}
        />
        <div className="flex justify-between text-[10px] text-text-muted tabular leading-none">
          <span>{fmt(meta.min, decimals)}</span>
          <span>{fmt(meta.max, decimals)}</span>
        </div>
      </div>

      {/* Numeric input */}
      <input
        type="number"
        value={Number.isFinite(value) ? value : ""}
        step={step}
        onChange={(e) => {
          const n = Number(e.target.value);
          if (!Number.isNaN(n)) onChange(n);
        }}
        className={cn(
          "w-[72px] shrink-0 rounded border bg-surface-2 px-2 py-1 text-right text-xs tabular text-text",
          "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent",
          outOfRange ? "border-warning" : "border-border",
        )}
      />
    </div>
  );
}
