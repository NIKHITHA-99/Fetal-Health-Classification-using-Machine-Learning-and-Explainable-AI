import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Info } from "lucide-react";
import { PageHeader } from "@/components/layout/PageHeader";
import { DataTable, type Column } from "@/components/ui/DataTable";
import { MetricCard } from "@/components/ui/MetricCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { StatRow } from "@/components/ui/StatRow";
import { Tooltip } from "@/components/ui/Tooltip";
import {
  useMetrics,
  type ClassReportEntry,
  type ClassificationReport,
  type RankedModelRow,
} from "@/lib/api";
import { CLASS_NAMES, CLASS_COLOR } from "@/lib/classColors";
import { cn } from "@/lib/utils";

const HEADLINE = ["xgboost", "ensemble_softmax", "ensemble_xgb_rf"];

function pct(v: number | null | undefined, decimals = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return v.toFixed(decimals);
}

/* ------------------------------------------------------------------ */
/* Confusion matrix                                                    */
/* ------------------------------------------------------------------ */

function ConfusionMatrix({ cm }: { cm: number[][] }) {
  const rowTotals = cm.map((r) => r.reduce((a, b) => a + b, 0));

  return (
    <div className="overflow-x-auto">
      <table className="border-collapse text-[13px]">
        <thead>
          <tr>
            <th className="h-8 px-2 text-left text-section uppercase font-medium text-text-muted">
              True \ Pred
            </th>
            {CLASS_NAMES.map((c) => (
              <th
                key={c}
                className="h-8 px-2 text-center text-section uppercase font-medium"
                style={{ color: CLASS_COLOR[c] }}
              >
                {c.slice(0, 4)}
              </th>
            ))}
            <th className="h-8 px-2 text-right text-section uppercase font-medium text-text-muted">
              n
            </th>
          </tr>
        </thead>
        <tbody>
          {cm.map((row, i) => (
            <tr key={i}>
              <td
                className="h-8 px-2 text-section uppercase font-medium whitespace-nowrap"
                style={{ color: CLASS_COLOR[CLASS_NAMES[i]] }}
              >
                {CLASS_NAMES[i]}
              </td>
              {row.map((v, j) => {
                const isDiag = i === j;
                const frac = rowTotals[i] ? v / rowTotals[i] : 0;
                return (
                  <td key={j} className="p-0.5">
                    <div
                      className={cn(
                        "flex h-9 w-16 items-center justify-center rounded border tabular",
                        isDiag && "font-semibold",
                      )}
                      style={{
                        borderColor: isDiag
                          ? `color-mix(in srgb, ${CLASS_COLOR[CLASS_NAMES[i]]} 45%, transparent)`
                          : "var(--border)",
                        backgroundColor: isDiag
                          ? `color-mix(in srgb, ${CLASS_COLOR[CLASS_NAMES[i]]} ${Math.round(frac * 18)}%, transparent)`
                          : v > 0
                            ? "var(--surface-2)"
                            : "transparent",
                        color: isDiag ? CLASS_COLOR[CLASS_NAMES[i]] : "var(--text)",
                      }}
                    >
                      {v}
                    </div>
                  </td>
                );
              })}
              <td className="h-8 px-2 text-right tabular text-text-muted">{rowTotals[i]}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Per-class report                                                    */
/* ------------------------------------------------------------------ */

function isEntry(v: ClassReportEntry | number | undefined): v is ClassReportEntry {
  return typeof v === "object" && v !== null;
}

function ClassReport({ report }: { report: ClassificationReport }) {
  const rows = CLASS_NAMES.map((c) => {
    const e = report[c];
    return { className: c, entry: isEntry(e) ? e : null };
  }).filter((r): r is { className: (typeof CLASS_NAMES)[number]; entry: ClassReportEntry } =>
    r.entry !== null,
  );

  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-[13px]">
        <thead>
          <tr className="border-b border-border">
            <th className="h-8 px-2 text-left text-section uppercase font-medium text-text-muted">
              Class
            </th>
            {["Prec", "Rec", "F1", "Supp"].map((h) => (
              <th
                key={h}
                className="h-8 px-2 text-right text-section uppercase font-medium text-text-muted"
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(({ className, entry }) => (
            <tr key={className} className="border-b border-border last:border-b-0">
              <td
                className="h-8 px-2 text-section uppercase font-medium"
                style={{ color: CLASS_COLOR[className] }}
              >
                {className}
              </td>
              <td className="h-8 px-2 text-right tabular">{entry.precision.toFixed(4)}</td>
              <td className="h-8 px-2 text-right tabular">{entry.recall.toFixed(4)}</td>
              <td className="h-8 px-2 text-right tabular">{entry.f1_score.toFixed(4)}</td>
              <td className="h-8 px-2 text-right tabular text-text-muted">{entry.support}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

export function MetricsPage() {
  const { data, isLoading, error } = useMetrics();
  const [selected, setSelected] = useState<string>("ensemble_softmax");

  const chartData = useMemo(() => {
    if (!data) return [];
    return data.ranked_table.map((r) => ({
      model: r.model,
      macro_f1: r.macro_f1,
      // ErrorBar expects [downward, upward] magnitudes.
      err: [
        Math.max(0, r.macro_f1 - r.macro_f1_ci_low),
        Math.max(0, r.macro_f1_ci_high - r.macro_f1),
      ] as [number, number],
      isSelected: r.model === selected,
    }));
  }, [data, selected]);

  const columns: Column<RankedModelRow>[] = [
    {
      key: "rank",
      header: "#",
      width: "40px",
      mono: true,
      render: (_r, i) => <span className="text-text-muted">{i + 1}</span>,
    },
    {
      key: "model",
      header: "Model",
      render: (r) => (
        <span className="flex items-center gap-2">
          <span className={cn(r.model === selected && "text-accent")}>{r.model}</span>
          {r.model === data?.baseline ? (
            <span className="rounded border border-border px-1 py-0.5 text-[10px] uppercase tracking-section text-text-muted">
              baseline
            </span>
          ) : null}
        </span>
      ),
    },
    {
      key: "accuracy",
      header: "Acc",
      align: "right",
      mono: true,
      render: (r) => pct(r.accuracy, 4),
    },
    {
      key: "macro_f1",
      header: "Macro F1",
      align: "right",
      mono: true,
      render: (r) => <span className="font-medium">{pct(r.macro_f1, 4)}</span>,
    },
    {
      key: "f1ci",
      header: "95% CI",
      align: "right",
      mono: true,
      render: (r) => (
        <span className="text-text-muted">
          [{pct(r.macro_f1_ci_low, 3)}, {pct(r.macro_f1_ci_high, 3)}]
        </span>
      ),
    },
    {
      key: "patho",
      header: "Patho recall",
      align: "right",
      mono: true,
      render: (r) => (
        <span style={{ color: CLASS_COLOR.Pathological }}>{pct(r.pathological_recall, 4)}</span>
      ),
    },
    {
      key: "pathoci",
      header: "95% CI",
      align: "right",
      mono: true,
      render: (r) => (
        <span className="text-text-muted">
          [{pct(r.pathological_recall_ci_low, 3)}, {pct(r.pathological_recall_ci_high, 3)}]
        </span>
      ),
    },
    { key: "mcc", header: "MCC", align: "right", mono: true, render: (r) => pct(r.mcc, 4) },
    {
      key: "mcnemar",
      header: "McNemar p",
      align: "right",
      mono: true,
      render: (r) =>
        r.mcnemar_p_vs_xgboost === null ? (
          <span className="text-text-muted">—</span>
        ) : (
          <span className={r.mcnemar_p_vs_xgboost < 0.05 ? "text-accent" : "text-text-muted"}>
            {r.mcnemar_p_vs_xgboost.toFixed(4)}
          </span>
        ),
    },
  ];

  if (isLoading) {
    return (
      <div>
        <PageHeader title="Model Metrics" description="Held-out test performance." />
        <p className="text-xs text-text-muted">Loading metrics…</p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div>
        <PageHeader title="Model Metrics" description="Held-out test performance." />
        <div className="rounded-lg border border-border bg-surface p-4 text-xs text-text-muted">
          Could not load metrics. Is the API running on port 8000?
        </div>
      </div>
    );
  }

  const best = data.ranked_table[0];
  const selectedRow = data.ranked_table.find((r) => r.model === selected) ?? best;
  const cm = data.confusion_matrices[selected];
  const report = data.classification_reports[selected];

  return (
    <div className="flex flex-col gap-6">
      <PageHeader
        title="Model Metrics"
        description={`Held-out test performance on ${data.n_test} cases. Ten configurations ranked by macro F1, with bootstrap confidence intervals and McNemar tests against ${data.baseline}.`}
      />

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricCard label="Best macro F1" value={best.macro_f1} decimals={4} hint={best.model} />
        <MetricCard
          label="Pathological recall"
          value={best.pathological_recall}
          decimals={4}
          hint={
            <span className="flex items-center gap-1">
              Clinically critical class
              <Tooltip content="Recall on the Pathological class is the primary clinical metric: a missed pathological case is far costlier than a false alarm.">
                <Info size={12} strokeWidth={1.5} className="text-text-muted" />
              </Tooltip>
            </span>
          }
        />
        <MetricCard
          label="Accuracy"
          value={best.accuracy}
          decimals={4}
          hint="Majority-class baseline 0.7793"
        />
        <MetricCard label="MCC" value={best.mcc} decimals={4} hint="Imbalance-robust correlation" />
      </div>

      <div className="rounded-lg border border-border bg-surface p-4">
        <SectionHeader aside={<span className="text-xs">click a bar to inspect</span>}>
          Macro F1 with 95% bootstrap CI
        </SectionHeader>
        <div className="mt-4 h-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 4, right: 8, bottom: 56, left: 0 }}>
              <CartesianGrid stroke="var(--border)" vertical={false} />
              <XAxis
                dataKey="model"
                angle={-35}
                textAnchor="end"
                interval={0}
                height={64}
                tick={{ fill: "var(--text-muted)", fontSize: 10, fontFamily: "JetBrains Mono" }}
                stroke="var(--border)"
              />
              <YAxis
                domain={[0.75, 0.95]}
                tick={{ fill: "var(--text-muted)", fontSize: 10, fontFamily: "JetBrains Mono" }}
                stroke="var(--border)"
                width={48}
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
                formatter={(v: number) => [v.toFixed(4), "macro F1"]}
              />
              <Bar
                dataKey="macro_f1"
                onClick={(d: { model?: string }) => d.model && setSelected(d.model)}
                cursor="pointer"
                radius={[2, 2, 0, 0]}
              >
                {chartData.map((d) => (
                  <Cell key={d.model} fill={d.isSelected ? "var(--accent)" : "var(--border)"} />
                ))}
                <ErrorBar
                  dataKey="err"
                  width={3}
                  strokeWidth={1}
                  stroke="var(--text-muted)"
                  direction="y"
                />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="mt-2 text-xs text-text-muted">
          Overlapping intervals indicate the leading models are not statistically distinguishable on
          this test set.
        </p>
      </div>

      <div className="flex flex-col gap-2">
        <SectionHeader>Ranked results — all configurations</SectionHeader>
        <DataTable
          columns={columns}
          data={data.ranked_table}
          getRowKey={(r) => r.model}
          onRowClick={(r) => setSelected(r.model)}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-lg border border-border bg-surface p-4">
          <SectionHeader>Confusion matrix — {selected}</SectionHeader>
          <div className="mt-4">
            {cm ? (
              <ConfusionMatrix cm={cm} />
            ) : (
              <p className="text-xs text-text-muted">No matrix available.</p>
            )}
          </div>
        </div>

        <div className="rounded-lg border border-border bg-surface p-4">
          <SectionHeader>Per-class report — {selected}</SectionHeader>
          <div className="mt-4">
            {report ? (
              <ClassReport report={report} />
            ) : (
              <p className="text-xs text-text-muted">
                Per-class reports are computed for the headline models only ({HEADLINE.join(", ")}).
              </p>
            )}
          </div>
        </div>

        <div className="rounded-lg border border-border bg-surface p-4">
          <SectionHeader>Summary — {selected}</SectionHeader>
          <div className="mt-2">
            <StatRow label="Accuracy" value={pct(selectedRow.accuracy, 4)} />
            <StatRow label="Macro F1" value={pct(selectedRow.macro_f1, 4)} />
            <StatRow label="Macro recall" value={pct(selectedRow.macro_recall, 4)} />
            <StatRow label="Weighted F1" value={pct(selectedRow.weighted_f1, 4)} />
            <StatRow label="Macro ROC-AUC (OvR)" value={pct(selectedRow.macro_roc_auc_ovr, 4)} />
            <StatRow label="MCC" value={pct(selectedRow.mcc, 4)} />
            <StatRow label="Pathological recall" value={pct(selectedRow.pathological_recall, 4)} />
            <StatRow
              label={`McNemar p vs ${data.baseline}`}
              value={
                selectedRow.mcnemar_p_vs_xgboost === null
                  ? "—"
                  : selectedRow.mcnemar_p_vs_xgboost.toFixed(4)
              }
            />
            <StatRow label="Source" value={selectedRow.source} mono={false} />
          </div>
        </div>
      </div>

      <p className="text-xs text-text-muted">
        Metrics are computed once on the held-out test split and served from stored artifacts. No
        model is refit at request time.
      </p>
    </div>
  );
}
