import { PageHeader } from "@/components/layout/PageHeader";
import { SectionHeader } from "@/components/ui/SectionHeader";

export function PredictPage() {
  return (
    <div>
      <PageHeader
        title="Single Prediction"
        description="Enter a cardiotocography reading to classify fetal health with per-feature explanation."
      />
      <div className="rounded-lg border border-border bg-surface p-4">
        <SectionHeader>Prediction</SectionHeader>
        <p className="mt-2 text-xs text-text-muted">Interface pending.</p>
      </div>
    </div>
  );
}
