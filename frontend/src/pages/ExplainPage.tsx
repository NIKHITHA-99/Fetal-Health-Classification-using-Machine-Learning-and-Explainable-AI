import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRight, Check, Minus } from "lucide-react";
import { PageHeader } from "@/components/layout/PageHeader";
import { DataTable, type Column } from "@/components/ui/DataTable";
import { MetricCard } from "@/components/ui/MetricCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { SegmentedControl } from "@/components/ui/SegmentedControl";
import { useFeatures, useGlobalExplain, type FeatureRankingRow } from "@/lib/api";
import { CLASS_NAMES, CLASS_COLOR } from "@/lib/classColors";
import { cn } from "@/lib/utils";

type View = "Overall" | "Normal" | "Suspect" | "Pathological";
const VIEWS: View[] = ["Overall", "Normal", "Suspect", "Pathological"];

function valueFor(row: FeatureRankingRow, view: View): number {
  if (view === "Overall") return row.overall_mean_abs_shap;
  const v = row[`mean_abs_shap_${view}`];
  return typeof v === "number" ? v : 0;
}

function colorFor(view: View): string {
  return view === "Overall" ? "var(--accent)" : CLASS_COLOR[view];
}

/** Shorten long feature names for axis labels without losing meaning. */
function shortLabel(name: string): string {
  return name
    .replace(/percentage_of_time_with_/g, "pct_")
    .replace(/abnormal_/g, "abn_")
    .replace(/mean_value_of_/g, "mean_")
    .replace(/short_term_variability/g, "STV")
    .replace(/long_term_variability/g, "LTV")
    .replace(/histogram_/g, "hist_")
    .replace(/_/g, " ");
}

export function ExplainPage() {
  const { data, isLoading, error } = useGlobalExplain();
  const { data: featureMeta } = useFeatures();
  const [view, setView] = useState<View>("Overall");
  const [topN, setTopN] = useState(10);

  const labelOf = useMemo(() => {
    const map = new Map<string, string>();
    featureMeta?.features.forEach((f) => map.set(f.name, f.label));
    return map;
  }, [featureMeta]);

  const descOf = useMemo(() => {
    const map = new Map<string, string>();
    featureMeta?.features.forEach((f) => map.set(f.name, f.description));
    return map;
  }, [featureMeta]);

  const chartData = useMemo(() => {
    if (!data) return [];
    return [...data.kernel_ranking]
      .map((r) => ({
        feature: r.feature,
        label: shortLabel(r.feature),
        value: valueFor(r, view),
      }))
      .sort((a, b) => b.value - a.value)
      .slice(0, topN)
      .reverse();
  }, [data, view, topN]);

  const rankColumns: Column<FeatureRankingRow>[] = [
    {
      key: "rank",
      header: "#",
      width: "40px",
      mono: true,
      render: (_r, i) => <span className="text-text-muted">{i + 1}</span>,
    },
    {
      key: "feature",
      header: "Feature",
      render: (r) => (
        <span className="flex flex-col">
          <span>{labelOf.get(r.feature) ?? shortLabel(r.feature)}</span>
          <span className="text-[10px] text-text-muted">{r.feature}</span>
        </span>
      ),
    },
    {
      key: "overall",
      header: "Overall",
      align: "right",
      mono: true,
      render: (r) => r.overall_mean_abs_shap.toFixed(5),
    },
    ...CLASS_NAMES.map<Column<FeatureRankingRow>>((c) => ({
      key: `c_${c}`,
      header: <span style={{ color: CLASS_COLOR[c] }}>{c.slice(0, 4)}</span>,
      align: "right",
      mono: true,
      render: (r) => valueFor(r, c).toFixed(5),
    })),
    {
      key: "bar",
      header: "",
      width: "120px",
      render: (r) => {
        const max = data?.kernel_ranking[0]?.overall_mean_abs_shap ?? 1;
        const w = max ? (r.overall_mean_abs_shap / max) * 100 : 0;
        return (
          <div className="h-1.5 w-full rounded-sm bg-surface-2">
            <div
              className="h-full rounded-sm"
              style={{ width: `${w}%`, backgroundColor: "var(--accent)" }}
            />
          </div>
        );
      },
    },
  ];

  if (isLoading) {
    return (
      <div>
        <PageHeader title="Global Explainability" description="Cohort-level feature attribution." />
        <p className="text-xs text-text-muted">Loading SHAP rankings…</p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div>
        <PageHeader title="Global Explainability" description="Cohort-level feature attribution." />
        <div className="rounded-lg border border-border bg-surface p-4 text-xs text-text-muted">
          Could not load explainability artifacts. Is the API running on port 8000?
        </div>
      </div>
    );
  }

  const agreementCount = data.top10_comparison.filter((r) => r.kernel === r.tree).length;

  return (
    <div className="flex flex-col gap-6">
      <PageHeader
        title="Global Explainability"
        description="Mean absolute SHAP attribution across the test cohort, computed with KernelExplainer on the weighted soft-voting ensemble and cross-checked against exact TreeExplainer attributions."
      />

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricCard
          label="Spearman ρ"
          value={data.spearman_rho}
          decimals={4}
          hint="Kernel vs Tree, all 21 features"
        />
        <MetricCard
          label="p-value"
          value={data.spearman_p_value.toExponential(2)}
          hint="Rank-correlation significance"
        />
        <MetricCard
          label="Top-10 agreement"
          value={`${agreementCount}/10`}
          hint="Identical rank positions"
        />
        <MetricCard
          label="Top driver"
          value={shortLabel(data.kernel_ranking[0]?.feature ?? "—")}
          hint="Highest mean |SHAP|"
        />
      </div>

      {/* Ranking chart */}
      <div className="rounded-lg border border-border bg-surface p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <SectionHeader>Mean absolute SHAP — {view.toLowerCase()}</SectionHeader>
          <div className="flex items-center gap-2">
            <SegmentedControl
              options={VIEWS.map((v) => ({ value: v, label: v }))}
              value={view}
              onChange={(v) => setView(v as View)}
            />
            <div className="flex items-center gap-1">
              {[10, 15, 21].map((n) => (
                <button
                  key={n}
                  onClick={() => setTopN(n)}
                  className={cn(
                    "h-7 rounded border px-2 text-xs tabular transition-colors duration-200 ease-out-clinical",
                    topN === n
                      ? "border-accent text-accent"
                      : "border-border text-text-muted hover:text-text",
                  )}
                >
                  top {n}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="mt-4" style={{ height: Math.max(260, chartData.length * 26 + 40) }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 4, right: 56, bottom: 4, left: 8 }}
            >
              <CartesianGrid stroke="var(--border)" horizontal={false} />
              <XAxis
                type="number"
                tick={{ fill: "var(--text-muted)", fontSize: 10, fontFamily: "JetBrains Mono" }}
                stroke="var(--border)"
              />
              <YAxis
                type="category"
                dataKey="label"
                width={150}
                tick={{ fill: "var(--text-muted)", fontSize: 10, fontFamily: "JetBrains Mono" }}
                stroke="var(--border)"
              />
              <RTooltip
                contentStyle={{
                  background: "var(--surface-2)",
                  border: "1px solid var(--border)",
                  borderRadius: 4,
                  fontSize: 12,
                  fontFamily: "JetBrains Mono",
                  color: "var(--text)",
                }}
                formatter={(v: number) => [v.toFixed(5), "mean |SHAP|"]}
              />
              <Bar dataKey="value" radius={[0, 2, 2, 0]} barSize={14}>
                {chartData.map((d) => (
                  <Cell key={d.feature} fill={colorFor(view)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <p className="mt-2 text-xs text-text-muted">
          {view === "Overall"
            ? "Averaged across all three output classes. Switch class to see which features drive each specific prediction type."
            : `Attribution magnitude for the ${view} output class only.`}
        </p>
      </div>

      {/* Kernel vs Tree */}
      <div className="rounded-lg border border-border bg-surface p-4">
        <SectionHeader
          aside={<span className="text-xs tabular">ρ = {data.spearman_rho.toFixed(4)}</span>}
        >
          Explainer cross-check — KernelExplainer vs TreeExplainer
        </SectionHeader>
        <p className="mt-2 text-xs text-text-muted">
          Two structurally different attribution methods — a model-agnostic sampling approximation
          over the three-model ensemble, and exact tree attributions on XGBoost — produce near
          identical rankings. This confirms the explanations reflect learned structure rather than
          sampling artefacts.
        </p>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full border-collapse text-[13px]">
            <thead>
              <tr className="border-b border-border bg-surface-2">
                <th className="h-8 px-3 text-left text-section uppercase font-medium text-text-muted">
                  Rank
                </th>
                <th className="h-8 px-3 text-left text-section uppercase font-medium text-text-muted">
                  KernelExplainer (ensemble)
                </th>
                <th className="h-8 w-8 px-1" />
                <th className="h-8 px-3 text-left text-section uppercase font-medium text-text-muted">
                  TreeExplainer (xgboost)
                </th>
                <th className="h-8 px-3 text-center text-section uppercase font-medium text-text-muted">
                  Match
                </th>
              </tr>
            </thead>
            <tbody>
              {data.top10_comparison.map((r) => {
                const match = r.kernel === r.tree;
                return (
                  <tr key={r.rank} className="border-b border-border last:border-b-0">
                    <td className="h-8 px-3 tabular text-text-muted">{r.rank}</td>
                    <td className="h-8 px-3">{shortLabel(r.kernel)}</td>
                    <td className="h-8 px-1 text-center">
                      <ArrowRight size={12} strokeWidth={1.5} className="text-text-muted" />
                    </td>
                    <td className="h-8 px-3">{shortLabel(r.tree)}</td>
                    <td className="h-8 px-3 text-center">
                      {match ? (
                        <Check size={14} strokeWidth={1.5} className="inline text-accent" />
                      ) : (
                        <Minus size={14} strokeWidth={1.5} className="inline text-text-muted" />
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Full ranking table */}
      <div className="flex flex-col gap-2">
        <SectionHeader aside={<span className="text-xs">{data.kernel_ranking.length} features</span>}>
          Full feature ranking
        </SectionHeader>
        <DataTable
          columns={rankColumns}
          data={data.kernel_ranking}
          getRowKey={(r) => r.feature}
        />
        {descOf.size > 0 ? (
          <p className="text-xs text-text-muted">
            Feature descriptions are available on the Predict page inputs.
          </p>
        ) : null}
      </div>

      <p className="text-xs text-text-muted">
        Research prototype for decision support, not a diagnostic device. Attributions explain model
        behaviour and do not establish clinical causation.
      </p>
    </div>
  );
}
