import { useMemo } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { PageHeader } from "@/components/layout/PageHeader";
import { DataTable, type Column } from "@/components/ui/DataTable";
import { MetricCard } from "@/components/ui/MetricCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { StatRow } from "@/components/ui/StatRow";
import {
  useCalibration,
  type AbstentionSweepRow,
  type CalibrationResponse,
  type CalibrationVariantStats,
} from "@/lib/api";

const VARIANTS = ["uncalibrated", "sigmoid", "isotonic"] as const;
type VariantName = (typeof VARIANTS)[number];

interface EceRow {
  variant: VariantName;
  chosen: boolean;
  macroEce: number;
  overallEce: number;
  brier: number;
  macroF1: number;
  accuracy: number;
}

const axisTick = {
  fill: "var(--text-muted)",
  fontSize: 10,
  fontFamily: "JetBrains Mono",
};

const tooltipStyle = {
  background: "var(--surface-2)",
  border: "1px solid var(--border)",
  borderRadius: 4,
  fontSize: 12,
  fontFamily: "JetBrains Mono",
  color: "var(--text)",
};

/* ------------------------------------------------------------------ */
/* Reliability diagram                                                 */
/* ------------------------------------------------------------------ */

function ReliabilityChart({
  uncal,
  chosen,
  chosenName,
}: {
  uncal: CalibrationVariantStats;
  chosen: CalibrationVariantStats;
  chosenName: string;
}) {
  const data = useMemo(() => {
    const rows: { predicted: number; uncalibrated: number | null; calibrated: number | null }[] = [];
    const u = uncal.bins.pooled_ovr;
    const c = chosen.bins.pooled_ovr;
    for (let i = 0; i < u.counts.length; i += 1) {
      const up = u.mean_predicted[i];
      const cp = c.mean_predicted[i];
      // Bin midpoint keeps both series on a shared x axis.
      rows.push({
        predicted: (i + 0.5) / u.counts.length,
        uncalibrated: up == null ? null : u.empirical_frequency[i],
        calibrated: cp == null ? null : c.empirical_frequency[i],
      });
    }
    return rows;
  }, [uncal, chosen]);

  return (
    <div className="rounded-lg border border-border bg-surface p-4">
      <SectionHeader aside={<span className="text-xs">10 bins, one-vs-rest pooled</span>}>
        Reliability diagram
      </SectionHeader>
      <div className="mt-4 h-[300px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 4, right: 12, bottom: 24, left: 0 }}>
            <CartesianGrid stroke="var(--border)" />
            <XAxis
              dataKey="predicted"
              type="number"
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={(v: number) => v.toFixed(2)}
              tick={axisTick}
              stroke="var(--border)"
              label={{
                value: "Mean predicted probability",
                position: "insideBottom",
                offset: -12,
                style: { fill: "var(--text-muted)", fontSize: 11 },
              }}
            />
            <YAxis
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={(v: number) => v.toFixed(2)}
              tick={axisTick}
              stroke="var(--border)"
              width={48}
            />
            <RTooltip
              contentStyle={tooltipStyle}
              formatter={(v: number, name: string) => [v?.toFixed(4) ?? "—", name]}
              labelFormatter={(v: number) => `predicted ${Number(v).toFixed(2)}`}
            />
            <Line
              type="linear"
              dataKey="predicted"
              stroke="var(--text-muted)"
              strokeDasharray="4 4"
              strokeWidth={1}
              dot={false}
              name="perfect"
              isAnimationActive={false}
            />
            <Line
              type="linear"
              dataKey="uncalibrated"
              stroke="var(--text-muted)"
              strokeWidth={1.75}
              dot={{ r: 2.5 }}
              connectNulls
              name="uncalibrated"
              isAnimationActive={false}
            />
            <Line
              type="linear"
              dataKey="calibrated"
              stroke="var(--accent)"
              strokeWidth={1.75}
              dot={{ r: 2.5 }}
              connectNulls
              name={chosenName}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-2 text-xs text-text-muted">
        Points on the dashed diagonal are perfectly calibrated. Points above it mean the
        model is under-confident at that probability; below, over-confident.
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Risk-coverage curve                                                 */
/* ------------------------------------------------------------------ */

function RiskCoverageChart({
  sweep,
  chosen,
}: {
  sweep: AbstentionSweepRow[];
  chosen: AbstentionSweepRow;
}) {
  const data = useMemo(
    () =>
      sweep
        .filter((r) => Number.isFinite(r.covered_accuracy))
        .map((r) => ({
          coverage: r.coverage,
          risk: 1 - r.covered_accuracy,
          tau: r.tau,
        })),
    [sweep],
  );

  return (
    <div className="rounded-lg border border-border bg-surface p-4">
      <SectionHeader
        aside={<span className="text-xs tabular">chosen &tau; = {chosen.tau.toFixed(2)}</span>}
      >
        Risk-coverage curve
      </SectionHeader>
      <div className="mt-4 h-[300px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 4, right: 12, bottom: 24, left: 0 }}>
            <CartesianGrid stroke="var(--border)" />
            <XAxis
              dataKey="coverage"
              type="number"
              domain={["dataMin", 1]}
              tickFormatter={(v: number) => v.toFixed(2)}
              tick={axisTick}
              stroke="var(--border)"
              label={{
                value: "Coverage (fraction auto-classified)",
                position: "insideBottom",
                offset: -12,
                style: { fill: "var(--text-muted)", fontSize: 11 },
              }}
            />
            <YAxis
              tickFormatter={(v: number) => v.toFixed(3)}
              tick={axisTick}
              stroke="var(--border)"
              width={52}
            />
            <RTooltip
              contentStyle={tooltipStyle}
              formatter={(v: number) => [v.toFixed(4), "risk"]}
              labelFormatter={(v: number) => `coverage ${Number(v).toFixed(4)}`}
            />
            <ReferenceLine
              x={chosen.coverage}
              stroke="var(--warning)"
              strokeWidth={1.25}
              label={{
                value: `τ = ${chosen.tau.toFixed(2)}`,
                position: "top",
                style: { fill: "var(--warning)", fontSize: 11, fontFamily: "JetBrains Mono" },
              }}
            />
            <Line
              type="monotone"
              dataKey="risk"
              stroke="var(--accent)"
              strokeWidth={1.75}
              dot={{ r: 2 }}
              name="selective risk"
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-2 text-xs text-text-muted">
        Selective risk is the error rate on the cases the model does classify. Referring
        more cases moves left along the curve and lowers risk on what remains.
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

export function CalibrationPage() {
  const query = useCalibration();

  if (query.isPending) {
    return (
      <div>
        <PageHeader title="Calibration" description="Probability quality and safe abstention." />
        <p className="py-8 text-xs text-text-muted">Loading calibration report…</p>
      </div>
    );
  }

  if (query.isError || !query.data) {
    return (
      <div>
        <PageHeader title="Calibration" description="Probability quality and safe abstention." />
        <div
          className="rounded border px-3 py-2 text-xs"
          style={{ borderColor: "var(--warning)", color: "var(--warning)" }}
        >
          Could not load the calibration report. Check that the API is running.
        </div>
      </div>
    );
  }

  const data: CalibrationResponse = query.data;
  const cal = data.calibration;
  const abst = data.abstention;
  const chosenName = cal.chosen_variant as VariantName;
  const chosenStats = cal[chosenName] as CalibrationVariantStats;
  const chosenTau = abst.chosen;

  const eceRows: EceRow[] = VARIANTS.map((v) => {
    const s = cal[v] as CalibrationVariantStats;
    return {
      variant: v,
      chosen: v === chosenName,
      macroEce: s.ece.macro,
      overallEce: s.overall_ece,
      brier: s.brier_ovr_mean,
      macroF1: s.macro_f1,
      accuracy: s.accuracy,
    };
  });

  const columns: Column<EceRow>[] = [
    {
      key: "variant",
      header: "Variant",
      render: (r) => (
        <span className={r.chosen ? "font-medium text-text" : undefined}>
          {r.variant}
          {r.chosen ? <span className="ml-2 text-[11px] text-text-muted">chosen</span> : null}
        </span>
      ),
    },
    { key: "macroEce", header: "Macro ECE", align: "right", mono: true,
      render: (r) => r.macroEce.toFixed(4) },
    { key: "overallEce", header: "Overall ECE", align: "right", mono: true,
      render: (r) => r.overallEce.toFixed(4) },
    { key: "brier", header: "Brier", align: "right", mono: true,
      render: (r) => r.brier.toFixed(4) },
    { key: "macroF1", header: "Macro F1", align: "right", mono: true,
      render: (r) => r.macroF1.toFixed(4) },
    { key: "accuracy", header: "Accuracy", align: "right", mono: true,
      render: (r) => r.accuracy.toFixed(4) },
  ];

  return (
    <div>
      <PageHeader
        title="Calibration"
        description="How well the predicted probabilities match observed frequencies, and when the model should defer to a specialist."
      />

      <div className="flex flex-col gap-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Chosen variant"
            value={chosenName}
            hint={`macro ECE ${chosenStats.ece.macro.toFixed(4)}`}
          />
          <MetricCard
            label="Macro ECE"
            value={chosenStats.ece.macro}
            decimals={4}
            hint={`uncalibrated ${(cal.uncalibrated as CalibrationVariantStats).ece.macro.toFixed(4)}`}
          />
          <MetricCard
            label="Threshold τ"
            value={chosenTau.tau}
            decimals={2}
            hint={abst.margin_definition}
          />
          <MetricCard
            label="Coverage"
            value={chosenTau.coverage}
            decimals={1}
            scale={100}
            unit="%"
            hint={`${(chosenTau.covered_accuracy * 100).toFixed(1)}% accuracy on covered cases`}
          />
        </div>

        <div
          className="rounded-lg border p-4"
          style={{
            borderColor: "var(--warning)",
            backgroundColor: "color-mix(in srgb, var(--warning) 6%, transparent)",
          }}
        >
          <SectionHeader>Abstention summary</SectionHeader>
          <p className="mt-2 text-[13px] leading-relaxed text-text">{abst.clinical_summary}</p>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <ReliabilityChart
            uncal={cal.uncalibrated as CalibrationVariantStats}
            chosen={chosenStats}
            chosenName={chosenName}
          />
          <RiskCoverageChart sweep={data.abstention_sweep} chosen={chosenTau} />
        </div>

        <div className="flex flex-col gap-2">
          <SectionHeader aside={<span className="text-xs tabular">n = {cal.n_test}</span>}>
            Calibration quality — uncalibrated vs calibrated
          </SectionHeader>
          <DataTable columns={columns} data={eceRows} getRowKey={(r) => r.variant} />
          <p className="text-xs text-text-muted">{cal.selection_reason}</p>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-lg border border-border bg-surface p-4">
            <SectionHeader>At the chosen threshold</SectionHeader>
            <div className="mt-2">
              <StatRow label="Threshold τ" value={chosenTau.tau.toFixed(2)} />
              <StatRow
                label="Coverage"
                value={`${(chosenTau.coverage * 100).toFixed(1)}% (${chosenTau.n_covered} cases)`}
              />
              <StatRow
                label="Accuracy on covered"
                value={`${(chosenTau.covered_accuracy * 100).toFixed(1)}%`}
              />
              <StatRow label="Macro F1 on covered" value={chosenTau.covered_macro_f1.toFixed(4)} />
              <StatRow
                label="Referred for review"
                value={`${((1 - chosenTau.coverage) * 100).toFixed(1)}% (${chosenTau.n_abstained} cases)`}
              />
              <StatRow
                label="Referred that were errors"
                value={
                  chosenTau.abstention_precision == null
                    ? "—"
                    : `${(chosenTau.abstention_precision * 100).toFixed(1)}% (${chosenTau.abstained_errors})`
                }
              />
              <StatRow
                label="Model errors caught"
                value={
                  chosenTau.error_recall == null
                    ? "—"
                    : `${(chosenTau.error_recall * 100).toFixed(1)}%`
                }
              />
            </div>
          </div>

          <div className="rounded-lg border border-border bg-surface p-4">
            <SectionHeader>Without abstention</SectionHeader>
            <div className="mt-2">
              <StatRow
                label="Accuracy on all cases"
                value={`${(abst.baseline_no_abstention.accuracy * 100).toFixed(1)}%`}
              />
              <StatRow
                label="Macro F1"
                value={abst.baseline_no_abstention.macro_f1.toFixed(4)}
              />
              <StatRow
                label="Total model errors"
                value={`${abst.baseline_no_abstention.n_errors} of ${abst.n_test}`}
              />
              <StatRow label="Selection rule" value={abst.selection_rule} mono={false} />
              <StatRow
                label="Knee fallback used"
                value={abst.used_knee_fallback ? "yes" : "no"}
                mono={false}
              />
            </div>
          </div>
        </div>

        <p className="mt-2 border-t border-border pt-3 text-[11px] leading-relaxed text-text-muted">
          Calibration and threshold selection were performed offline on the held-out test
          set; no model is refitted at request time. Research prototype for decision
          support, not a diagnostic device.
        </p>
      </div>
    </div>
  );
}
