import { useState } from "react";
import { ArrowDown, ArrowUp } from "lucide-react";
import {
  useCounterfactual,
  type ClassName,
  type CounterfactualItem,
  type CTGFeatures,
} from "@/lib/api";
import { CLASS_NAMES } from "@/lib/classColors";
import { Button } from "@/components/ui/Button";
import { ClassBadge } from "@/components/ui/ClassBadge";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { SegmentedControl } from "@/components/ui/SegmentedControl";

interface CounterfactualPanelProps {
  values: CTGFeatures;
  predictedLabel: ClassName | null;
  featureLabels: Record<string, string>;
  /** Reports the top counterfactual so the chat assistant can be told about it. */
  onResult?: (top: CounterfactualItem | null) => void;
}

function fmt(v: number): string {
  if (Number.isInteger(v)) return String(v);
  const a = Math.abs(v);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toFixed(4);
}

/** "Reducing X from a to b and raising Y ... would reclassify this case as Z." */
function leadLine(
  cf: CounterfactualItem,
  featureLabels: Record<string, string>,
): string {
  const parts = cf.changes.map((c) => {
    const label = (featureLabels[c.feature] ?? c.feature).toLowerCase();
    const verb = c.direction === "decrease" ? "reducing" : "raising";
    return `${verb} ${label} from ${fmt(c.from_value)} to ${fmt(c.to_value)}`;
  });
  const joined =
    parts.length === 1
      ? parts[0]
      : `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}`;
  const sentence = joined.charAt(0).toUpperCase() + joined.slice(1);
  return `${sentence} would reclassify this case as ${cf.predicted_label}.`;
}

function ChangeRow({
  change,
  featureLabels,
}: {
  change: CounterfactualItem["changes"][number];
  featureLabels: Record<string, string>;
}) {
  const up = change.direction === "increase";
  const Icon = up ? ArrowUp : ArrowDown;
  return (
    <div className="flex items-center justify-between gap-3 border-b border-border py-1.5 last:border-b-0">
      <span className="flex min-w-0 items-center gap-1.5 text-xs text-text-muted">
        <Icon
          size={12}
          strokeWidth={1.5}
          style={{ color: up ? "var(--accent)" : "var(--warning)" }}
          className="shrink-0"
        />
        <span className="truncate">{featureLabels[change.feature] ?? change.feature}</span>
      </span>
      <span className="shrink-0 text-[13px] tabular text-text">
        {fmt(change.from_value)}
        <span className="mx-1.5 text-text-muted">&rarr;</span>
        {fmt(change.to_value)}
      </span>
    </div>
  );
}

function CounterfactualCard({
  cf,
  index,
  featureLabels,
}: {
  cf: CounterfactualItem;
  index: number;
  featureLabels: Record<string, string>;
}) {
  return (
    <div className="rounded-lg border border-border bg-surface-2 p-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-[11px] text-text-muted tabular">#{index}</span>
          <ClassBadge label={cf.predicted_label} size="sm" />
        </div>
        <span className="text-[11px] text-text-muted tabular">
          {cf.n_features_changed} feature{cf.n_features_changed === 1 ? "" : "s"} changed
        </span>
      </div>

      <p className="mt-2 text-[13px] leading-relaxed text-text">
        {leadLine(cf, featureLabels)}
      </p>

      <div className="mt-2">
        {cf.changes.map((c) => (
          <ChangeRow key={c.feature} change={c} featureLabels={featureLabels} />
        ))}
      </div>

      <div className="mt-2 flex items-center gap-3 border-t border-border pt-2 text-[11px] text-text-muted tabular">
        <span>
          p <span className="text-text">{(cf.calibrated_probability * 100).toFixed(1)}%</span>
        </span>
        <span className="text-border">|</span>
        <span>
          margin <span className="text-text">{cf.margin.toFixed(3)}</span>
        </span>
      </div>
    </div>
  );
}

/**
 * "What would change this prediction?" — counterfactual explanations.
 *
 * SHAP above explains why this case was classified as it was; this panel shows
 * what would have to change for it to be classified otherwise. Results are
 * generated on request, not live, because the search takes a few seconds.
 */
export function CounterfactualPanel({
  values,
  predictedLabel,
  featureLabels,
  onResult,
}: CounterfactualPanelProps) {
  const cf = useCounterfactual();

  const predIdx = predictedLabel ? CLASS_NAMES.indexOf(predictedLabel) : -1;
  // Default target: the next-less-severe class (Pathological -> Suspect -> Normal).
  const defaultTarget: ClassName = CLASS_NAMES[predIdx > 0 ? predIdx - 1 : 0];
  const [target, setTarget] = useState<ClassName>(defaultTarget);
  const [askedFor, setAskedFor] = useState<ClassName | null>(null);

  // SegmentedControl is string-keyed, so the selector works in class names and
  // the index is derived only at call time.
  const options = CLASS_NAMES.filter((c) => c !== predictedLabel).map((c) => ({
    value: c,
    label: c,
  }));

  const disabled = predIdx < 0 || options.length === 0;
  const result = cf.data;
  const activeTarget = options.some((o) => o.value === target) ? target : options[0]?.value;

  const handleRun = () => {
    if (!activeTarget) return;
    setAskedFor(activeTarget);
    cf.mutate(
      {
        features: values,
        target_class: CLASS_NAMES.indexOf(activeTarget),
        k: 3,
      },
      { onSuccess: (res) => onResult?.(res.counterfactuals[0] ?? null) },
    );
  };

  return (
    <div className="flex flex-col gap-2">
      <SectionHeader
        aside={
          options.length > 0 ? (
            <SegmentedControl<ClassName>
              options={options}
              value={activeTarget ?? null}
              onChange={setTarget}
            />
          ) : null
        }
      >
        What would change this prediction?
      </SectionHeader>

      <p className="text-xs leading-relaxed text-text-muted">
        The smallest physiologically plausible changes that would move this reading to the
        selected class. Every suggestion stays inside the training range for its feature.
      </p>

      <div>
        <Button
          size="sm"
          variant="outline"
          onClick={handleRun}
          disabled={disabled || cf.isPending}
        >
          {cf.isPending ? "Searching…" : "Find counterfactuals"}
        </Button>
      </div>

      {cf.isError ? (
        <div
          className="rounded border px-3 py-2 text-xs"
          style={{ borderColor: "var(--warning)", color: "var(--warning)" }}
        >
          Counterfactual search failed. Check that the API is running.
        </div>
      ) : null}

      {result && !cf.isPending ? (
        result.counterfactuals.length > 0 ? (
          <div className="flex flex-col gap-2">
            {result.counterfactuals.map((c, i) => (
              <CounterfactualCard
                key={i}
                cf={c}
                index={i + 1}
                featureLabels={featureLabels}
              />
            ))}
            <p className="text-[11px] text-text-muted tabular">
              search {result.elapsed_ms.toFixed(0)} ms · margin threshold{" "}
              {result.tau.toFixed(2)} · {result.calibration_variant} calibration
            </p>
          </div>
        ) : (
          <p className="rounded border border-border bg-surface-2 px-3 py-2 text-[13px] leading-relaxed text-text-muted">
            No plausible change within physiological ranges reclassifies this case
            {askedFor != null ? ` as ${askedFor}` : ""}.
          </p>
        )
      ) : null}
    </div>
  );
}
