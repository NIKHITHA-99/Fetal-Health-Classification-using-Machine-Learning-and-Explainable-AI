import { PageHeader } from "@/components/layout/PageHeader";
import { SectionHeader } from "@/components/ui/SectionHeader";

export function ExplainPage() {
  return (
    <div>
      <PageHeader
        title="Global Explainability"
        description="Feature importance across the cohort, with a KernelExplainer versus TreeExplainer cross-check."
      />
      <div className="rounded-lg border border-border bg-surface p-4">
        <SectionHeader>Feature Importance</SectionHeader>
        <p className="mt-2 text-xs text-text-muted">Interface pending.</p>
      </div>
    </div>
  );
}
