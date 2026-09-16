import { PageHeader } from "@/components/layout/PageHeader";
import { SectionHeader } from "@/components/ui/SectionHeader";

export function MetricsPage() {
  return (
    <div>
      <PageHeader
        title="Model Metrics"
        description="Held-out test performance across all ten models, with confusion matrices and per-class reports."
      />
      <div className="rounded-lg border border-border bg-surface p-4">
        <SectionHeader>Test Performance</SectionHeader>
        <p className="mt-2 text-xs text-text-muted">Interface pending.</p>
      </div>
    </div>
  );
}
