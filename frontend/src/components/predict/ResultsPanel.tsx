import { useState } from "react";
import { Clock } from "lucide-react";
import type {
  CalibratedPredictResponse,
  ClassName,
  CounterfactualItem,
  CTGFeatures,
  ExplainResponse,
  PredictResponse,
  ShapItem,
} from "@/lib/api";
import { CLASS_COLOR, CLASS_NAMES } from "@/lib/classColors";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { SegmentedControl } from "@/components/ui/SegmentedControl";
import { IndeterminateBar } from "@/components/ui/IndeterminateBar";
import { AbstainBanner, AbstainExplanation, MarginReadout } from "./AbstainBanner";
import { ChatPanel } from "./ChatPanel";
import { ClassBadgeBanner } from "./ClassBadgeBanner";
import { CounterfactualPanel } from "./CounterfactualPanel";
import { PlainSummary } from "./PlainSummary";
import { ProbabilityBars } from "./ProbabilityBars";
import { ShapWaterfall } from "./ShapWaterfall";

interface ResultsPanelProps {
  predict: CalibratedPredictResponse | null;
  explain: ExplainResponse | null;
  selectedClass: ClassName;
  onSelectClass: (c: ClassName) => void;
  loading: boolean;
  errorMsg: string | null;
  featureLabels: Record<string, string>;
  /** Current form values, passed through to the counterfactual search. */
  values: CTGFeatures;
}

function shapForClass(
  explain: ExplainResponse | null,
  predict: PredictResponse | null,
  cls: ClassName,
): { items: ShapItem[]; base: number } | null {
  if (explain) {
    const pc = explain.per_class.find((p) => p.class_label === cls);
    if (pc) return { items: pc.shap_values, base: pc.base_value };
  }
  if (predict && predict.predicted_label === cls) {
    return { items: predict.shap_values, base: predict.base_value };
  }
  return null;
}

export function ResultsPanel({
  predict,
  explain,
  selectedClass,
  onSelectClass,
  loading,
  errorMsg,
  featureLabels,
  values,
}: ResultsPanelProps) {
  const shap = shapForClass(explain, predict, selectedClass);
  // Held here so the chat assistant can be given the counterfactual the user
  // is actually looking at.
  const [topCf, setTopCf] = useState<CounterfactualItem | null>(null);

  return (
    <div className="flex flex-col gap-4 rounded-lg border border-border bg-surface">
      <IndeterminateBar active={loading} className="rounded-t-lg" />

      <div className="flex flex-col gap-4 px-4 pb-4">
        {predict?.abstain ? (
          <div className="flex flex-col gap-3">
            <AbstainBanner margin={predict.margin} tau={predict.tau} />
            <AbstainExplanation />
          </div>
        ) : (
          <div className="flex flex-col gap-2">
            <ClassBadgeBanner
              label={predict?.predicted_label ?? null}
              confidence={predict?.confidence ?? null}
            />
            {predict ? (
              <MarginReadout
                margin={predict.margin}
                tau={predict.tau}
                calibratedConfidence={predict.calibrated_confidence}
              />
            ) : null}
          </div>
        )}

        {errorMsg ? (
          <div
            className="rounded border px-3 py-2 text-xs"
            style={{ borderColor: "var(--warning)", color: "var(--warning)" }}
          >
            {errorMsg}
          </div>
        ) : null}

        <div className="flex flex-col gap-2">
          <SectionHeader>Class Probabilities</SectionHeader>
          <ProbabilityBars probabilities={predict?.probabilities ?? null} />
        </div>

        <div className="flex flex-col gap-2">
          <SectionHeader
            aside={
              <SegmentedControl<ClassName>
                options={CLASS_NAMES.map((c) => ({ value: c, label: c }))}
                value={selectedClass}
                onChange={onSelectClass}
              />
            }
          >
            SHAP Attribution
          </SectionHeader>
          {shap ? (
            <ShapWaterfall
              items={shap.items}
              baseValue={shap.base}
              classColor={CLASS_COLOR[selectedClass]}
              featureLabels={featureLabels}
            />
          ) : (
            <p className="py-6 text-center text-xs text-text-muted">
              {predict ? "Loading attribution…" : "Awaiting input"}
            </p>
          )}
        </div>

        {predict ? (
          <div className="border-t border-border pt-4">
            <CounterfactualPanel
              values={values}
              predictedLabel={predict.predicted_label}
              featureLabels={featureLabels}
              onResult={setTopCf}
            />
          </div>
        ) : null}

        {predict ? (
          <div className="flex flex-col gap-2">
            <SectionHeader>Summary</SectionHeader>
            <PlainSummary
              items={predict.shap_values}
              predictedLabel={predict.predicted_label}
              featureLabels={featureLabels}
            />
          </div>
        ) : null}

        {predict ? (
          <ChatPanel
            values={values}
            predict={predict}
            counterfactual={topCf}
            featureLabels={featureLabels}
          />
        ) : null}

        <div className="flex items-center gap-1.5 border-t border-border pt-2 text-[11px] text-text-muted">
          <Clock size={11} strokeWidth={1.5} />
          <span className="tabular">
            {predict ? `inference ${predict.inference_time_ms.toFixed(1)} ms` : "—"}
          </span>
        </div>
      </div>
    </div>
  );
}
