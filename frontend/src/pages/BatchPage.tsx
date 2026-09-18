import { useCallback, useMemo, useRef, useState } from "react";
import { AlertTriangle, Download, FileUp, Trash2, Upload } from "lucide-react";
import { PageHeader } from "@/components/layout/PageHeader";
import { Button } from "@/components/ui/Button";
import { ClassBadge } from "@/components/ui/ClassBadge";
import { DataTable, type Column } from "@/components/ui/DataTable";
import { IndeterminateBar } from "@/components/ui/IndeterminateBar";
import { MetricCard } from "@/components/ui/MetricCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import {
  useBatchPredict,
  useFeatures,
  type BatchPrediction,
  type CTGFeatures,
} from "@/lib/api";
import { CLASS_NAMES, CLASS_COLOR } from "@/lib/classColors";
import { CsvValidationError, downloadResultsCsv, parseFeatureCsv } from "@/lib/csv";
import { cn } from "@/lib/utils";

export function BatchPage() {
  const { data: featureMeta } = useFeatures();
  const batch = useBatchPredict();
  const inputRef = useRef<HTMLInputElement>(null);

  const [rows, setRows] = useState<CTGFeatures[]>([]);
  const [fileName, setFileName] = useState<string | null>(null);
  const [parseError, setParseError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const featureNames = useMemo(
    () => featureMeta?.features.map((f) => f.name) ?? [],
    [featureMeta],
  );

  const handleFile = useCallback(
    async (file: File) => {
      setParseError(null);
      batch.reset();
      setRows([]);
      setFileName(file.name);

      if (featureNames.length === 0) {
        setParseError("Feature metadata has not loaded yet. Try again in a moment.");
        return;
      }

      try {
        const text = await file.text();
        const parsed = parseFeatureCsv(text, featureNames);
        setRows(parsed.rows);
        batch.mutate(parsed.rows);
      } catch (e) {
        if (e instanceof CsvValidationError) {
          setParseError(e.message);
        } else {
          setParseError(e instanceof Error ? e.message : "Could not read the file.");
        }
      }
    },
    [batch, featureNames],
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      const file = e.dataTransfer.files?.[0];
      if (file) void handleFile(file);
    },
    [handleFile],
  );

  const reset = () => {
    setRows([]);
    setFileName(null);
    setParseError(null);
    batch.reset();
    if (inputRef.current) inputRef.current.value = "";
  };

  const result = batch.data;

  const columns: Column<BatchPrediction>[] = [
    {
      key: "row",
      header: "Row",
      width: "56px",
      mono: true,
      render: (_r, i) => <span className="text-text-muted">{i + 1}</span>,
    },
    {
      key: "label",
      header: "Prediction",
      width: "150px",
      render: (r) => <ClassBadge label={r.predicted_label} size="sm" />,
    },
    {
      key: "confidence",
      header: "Confidence",
      align: "right",
      mono: true,
      width: "110px",
      render: (r) => r.confidence.toFixed(4),
    },
    ...CLASS_NAMES.map<Column<BatchPrediction>>((c) => ({
      key: `p_${c}`,
      header: <span style={{ color: CLASS_COLOR[c] }}>P({c.slice(0, 4)})</span>,
      align: "right",
      mono: true,
      render: (r) => (r.probabilities[c] ?? 0).toFixed(4),
    })),
    {
      key: "dist",
      header: "Distribution",
      width: "140px",
      render: (r) => (
        <div className="flex h-1.5 w-full overflow-hidden rounded-sm bg-surface-2">
          {CLASS_NAMES.map((c) => (
            <div
              key={c}
              style={{
                width: `${(r.probabilities[c] ?? 0) * 100}%`,
                backgroundColor: CLASS_COLOR[c],
              }}
            />
          ))}
        </div>
      ),
    },
  ];

  return (
    <div className="flex flex-col gap-6">
      <PageHeader
        title="Batch Prediction"
        description="Classify up to 500 cardiotocography readings in a single request. The CSV must contain all 21 feature columns; extra columns such as orig_index or fetal_health are ignored."
      />

      {/* Upload */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          "rounded-lg border border-dashed bg-surface p-8 transition-colors duration-200 ease-out-clinical",
          dragging ? "border-accent" : "border-border",
        )}
      >
        <div className="flex flex-col items-start gap-3">
          <div className="flex items-center gap-2 text-text-muted">
            <FileUp size={16} strokeWidth={1.5} />
            <span className="text-section uppercase font-medium">CSV input</span>
          </div>
          <p className="text-[13px] text-text">
            Drop a CSV here, or select a file. A ready-made example is{" "}
            <span className="tabular">data/processed/X_test.csv</span>.
          </p>
          <div className="flex items-center gap-2">
            <Button variant="accent" size="md" onClick={() => inputRef.current?.click()}>
              <Upload size={14} strokeWidth={1.5} />
              Select CSV
            </Button>
            {fileName ? (
              <Button variant="ghost" size="md" onClick={reset}>
                <Trash2 size={14} strokeWidth={1.5} />
                Clear
              </Button>
            ) : null}
          </div>
          {fileName ? (
            <p className="text-xs text-text-muted tabular">
              {fileName}
              {rows.length > 0 ? ` · ${rows.length} rows parsed` : ""}
            </p>
          ) : null}
          <input
            ref={inputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleFile(file);
            }}
          />
        </div>
        <IndeterminateBar active={batch.isPending} className="mt-4" />
      </div>

      {/* Errors */}
      {parseError ? (
        <div
          className="flex items-start gap-2 rounded-lg border p-3 text-[13px]"
          style={{
            borderColor: "color-mix(in srgb, var(--warning) 45%, transparent)",
            backgroundColor: "color-mix(in srgb, var(--warning) 10%, transparent)",
          }}
        >
          <AlertTriangle
            size={14}
            strokeWidth={1.5}
            className="mt-0.5 shrink-0"
            style={{ color: "var(--warning)" }}
          />
          <div>
            <p className="font-medium text-text">CSV validation failed</p>
            <p className="mt-0.5 text-text-muted">{parseError}</p>
          </div>
        </div>
      ) : null}

      {batch.error ? (
        <div className="rounded-lg border border-border bg-surface p-3 text-[13px] text-text-muted">
          Prediction request failed: {batch.error.detail ?? batch.error.message}
        </div>
      ) : null}

      {/* Results */}
      {result ? (
        <>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
            <MetricCard label="Rows scored" value={result.n} />
            {CLASS_NAMES.map((c) => (
              <MetricCard
                key={c}
                label={c}
                value={result.class_summary[c] ?? 0}
                hint={`${(((result.class_summary[c] ?? 0) / result.n) * 100).toFixed(1)}% of batch`}
              />
            ))}
            <MetricCard
              label="Latency"
              value={result.inference_time_ms}
              decimals={1}
              unit="ms"
              hint={`${(result.inference_time_ms / result.n).toFixed(2)} ms per row`}
            />
          </div>

          {/* Class distribution strip */}
          <div className="rounded-lg border border-border bg-surface p-4">
            <SectionHeader>Predicted class distribution</SectionHeader>
            <div className="mt-3 flex h-6 overflow-hidden rounded border border-border">
              {CLASS_NAMES.map((c) => {
                const n = result.class_summary[c] ?? 0;
                const w = result.n ? (n / result.n) * 100 : 0;
                if (w === 0) return null;
                return (
                  <div
                    key={c}
                    className="flex items-center justify-center text-[10px] font-medium tabular"
                    style={{
                      width: `${w}%`,
                      backgroundColor: `color-mix(in srgb, ${CLASS_COLOR[c]} 22%, transparent)`,
                      color: CLASS_COLOR[c],
                      borderRight: "1px solid var(--border)",
                    }}
                    title={`${c}: ${n}`}
                  >
                    {w > 8 ? `${c} ${n}` : n}
                  </div>
                );
              })}
            </div>
          </div>

          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <SectionHeader>Results</SectionHeader>
              <Button
                variant="outline"
                size="sm"
                onClick={() =>
                  downloadResultsCsv(
                    rows,
                    result.predictions,
                    featureNames,
                    CLASS_NAMES,
                    "batch_results.csv",
                  )
                }
              >
                <Download size={13} strokeWidth={1.5} />
                Download CSV
              </Button>
            </div>
            <DataTable
              columns={columns}
              data={result.predictions}
              getRowKey={(r, i) => `${r.index}-${i}`}
            />
          </div>
        </>
      ) : null}

      <p className="text-xs text-text-muted">
        Research prototype for decision support, not a diagnostic device. Batch predictions require
        qualified clinical review.
      </p>
    </div>
  );
}
