import { animate } from "framer-motion";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  useExamples,
  useExplain,
  useFeatures,
  usePredictCalibrated,
  type ClassName,
  type CTGFeatures,
  type ExampleCase,
  type FeatureMeta,
} from "@/lib/api";
import { useDebounce } from "@/lib/useDebounce";
import { PageHeader } from "@/components/layout/PageHeader";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/Tabs";
import { BatchTab } from "@/components/predict/BatchTab";
import { ExampleSelector, type InputMode } from "@/components/predict/ExampleSelector";
import { FeatureForm } from "@/components/predict/FeatureForm";
import { ResultsPanel } from "@/components/predict/ResultsPanel";

function FooterCaveat() {
  return (
    <p className="mt-6 border-t border-border pt-3 text-[11px] leading-relaxed text-text-muted">
      Research prototype for decision support, not a diagnostic device. Predictions
      require qualified clinical review before any care decision.
    </p>
  );
}

export function PredictPage() {
  const featuresQuery = useFeatures();
  const examplesQuery = useExamples();

  return (
    <div>
      <PageHeader
        title="Single Prediction"
        description="Enter a cardiotocography reading to classify fetal health with live, per-feature explanation."
      />
      <Tabs defaultValue="predict">
        <TabsList>
          <TabsTrigger value="predict">Predict</TabsTrigger>
          <TabsTrigger value="batch">Batch</TabsTrigger>
        </TabsList>

        <TabsContent value="predict" className="pt-4">
          {featuresQuery.data && examplesQuery.data ? (
            <PredictInterface
              features={featuresQuery.data.features}
              groups={featuresQuery.data.groups}
              examples={examplesQuery.data.examples}
            />
          ) : (
            <p className="py-8 text-xs text-text-muted">Loading feature metadata…</p>
          )}
        </TabsContent>

        <TabsContent value="batch" className="pt-4">
          {featuresQuery.data ? (
            <BatchTab features={featuresQuery.data.features} />
          ) : (
            <p className="py-8 text-xs text-text-muted">Loading feature metadata…</p>
          )}
        </TabsContent>
      </Tabs>

      <FooterCaveat />
    </div>
  );
}

interface PredictInterfaceProps {
  features: FeatureMeta[];
  groups: string[];
  examples: ExampleCase[];
}

function PredictInterface({ features, groups, examples }: PredictInterfaceProps) {
  const medianValues = useMemo(() => {
    const v: CTGFeatures = {};
    for (const f of features) v[f.name] = f.median;
    return v;
  }, [features]);

  const featureLabels = useMemo(() => {
    const m: Record<string, string> = {};
    for (const f of features) m[f.name] = f.label;
    return m;
  }, [features]);

  const [values, setValues] = useState<CTGFeatures>(medianValues);
  const [mode, setMode] = useState<InputMode>("Custom");
  const [selectedClass, setSelectedClass] = useState<ClassName>("Normal");
  const userPickedClass = useRef(false);
  const animRef = useRef<ReturnType<typeof animate> | null>(null);

  const debounced = useDebounce(values, 250);
  const predict = usePredictCalibrated();
  const explain = useExplain();

  // Fire live prediction + explanation whenever the debounced inputs settle.
  useEffect(() => {
    predict.mutate(debounced);
    explain.mutate(debounced);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [debounced]);

  // Follow the predicted class in the SHAP toggle unless the user overrode it.
  useEffect(() => {
    if (predict.data && !userPickedClass.current) {
      setSelectedClass(predict.data.predicted_label);
    }
  }, [predict.data]);

  const animateTo = (target: CTGFeatures) => {
    animRef.current?.stop();
    const from = { ...values };
    animRef.current = animate(0, 1, {
      duration: 0.2,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (t) => {
        const next: CTGFeatures = {};
        for (const f of features) next[f.name] = from[f.name] + (target[f.name] - from[f.name]) * t;
        setValues(next);
      },
      onComplete: () => setValues(target),
    });
  };

  const handleSelectExample = (ex: ExampleCase) => {
    setMode(ex.name);
    userPickedClass.current = false;
    animateTo({ ...ex.feature_values });
  };

  const handleReset = () => {
    setMode("Custom");
    userPickedClass.current = false;
    animateTo({ ...medianValues });
  };

  const handleFieldChange = (feature: string, value: number) => {
    setMode("Custom");
    setValues((prev) => ({ ...prev, [feature]: value }));
  };

  const handleSelectClass = (c: ClassName) => {
    userPickedClass.current = true;
    setSelectedClass(c);
  };

  const errorMsg = predict.isError
    ? predict.error?.status === 422
      ? "One or more values are outside the accepted range; adjust them to get a prediction."
      : "Prediction request failed. Check that the API is running."
    : null;

  return (
    <div className="flex flex-col gap-4">
      <ExampleSelector
        mode={mode}
        examples={examples}
        onSelectExample={handleSelectExample}
        onReset={handleReset}
      />

      <div className="flex flex-col gap-4 lg:flex-row">
        <div className="min-w-0 flex-1">
          <FeatureForm
            features={features}
            groups={groups}
            values={values}
            onChange={handleFieldChange}
          />
        </div>
        <div className="w-full lg:w-[420px] lg:shrink-0">
          <ResultsPanel
            predict={predict.data ?? null}
            explain={explain.data ?? null}
            selectedClass={selectedClass}
            onSelectClass={handleSelectClass}
            loading={predict.isPending || explain.isPending}
            errorMsg={errorMsg}
            featureLabels={featureLabels}
            values={debounced}
          />
        </div>
      </div>
    </div>
  );
}
