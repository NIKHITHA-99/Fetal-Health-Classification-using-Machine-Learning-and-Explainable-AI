import { PageHeader } from "@/components/layout/PageHeader";
import { SectionHeader } from "@/components/ui/SectionHeader";

export function BatchPage() {
  return (
    <div>
      <PageHeader
        title="Batch Prediction"
        description="Classify up to 500 cardiotocography readings at once and review the class distribution."
      />
      <div className="rounded-lg border border-border bg-surface p-4">
        <SectionHeader>Batch</SectionHeader>
        <p className="mt-2 text-xs text-text-muted">Interface pending.</p>
      </div>
    </div>
  );
}
