import { Download, FileUp, TriangleAlert } from "lucide-react";
import { useRef, useState } from "react";
import {
  useBatchPredict,
  type BatchPrediction,
  type BatchResponse,
  type ClassName,
  type CTGFeatures,
  type FeatureMeta,
} from "@/lib/api";
import { CLASS_NAMES } from "@/lib/classColors";
import { CsvValidationError, downloadResultsCsv, parseFeatureCsv } from "@/lib/csv";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/Button";
import { ClassBadge } from "@/components/ui/ClassBadge";
import { DataTable, type Column } from "@/components/ui/DataTable";
import { SectionHeader } from "@/components/ui/SectionHeader";

interface BatchTabProps {
  features: FeatureMeta[];
}

export function BatchTab({ features }: BatchTabProps) {
  const featureNames = features.map((f) => f.name);
  const [error, setError] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [rows, setRows] = useState<CTGFeatures[]>([]);
  const [result, setResult] = useState<BatchResponse | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const batch = useBatchPredict();

  const handleFile = async (file: File) => {
    setError(null);
    setResult(null);
    setFileName(file.name);
    try {
      const text = await file.text();
      const parsed = parseFeatureCsv(text, featureNames);
      setRows(parsed.rows);
      const res = await batch.mutateAsync(parsed.rows);
      setResult(res);
    } catch (e) {
      setRows([]);
      if (e instanceof CsvValidationError) setError(e.message);
      else if (e instanceof Error) setError(e.message);
      else setError("Failed to process file.");
    }
  };

  const columns: Column<BatchPrediction>[] = [
    { key: "index", header: "#", width: "48px", mono: true, render: (r) => r.index + 1 },
    {
      key: "class",
      header: "Prediction",
      render: (r) => <ClassBadge label={r.predicted_label} size="sm" />,
    },
    {
      key: "confidence",
      header: "Confidence",
      align: "right",
      mono: true,
      render: (r) => `${(r.confidence * 100).toFixed(1)}%`,
    },
    ...CLASS_NAMES.map(
      (c): Column<BatchPrediction> => ({
        key: `p_${c}`,
        header: c,
        align: "right",
        mono: true,
        render: (r) => `${((r.probabilities[c] ?? 0) * 100).toFixed(1)}%`,
      }),
    ),
  ];

  return (
    <div className="flex flex-col gap-4">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const file = e.dataTransfer.files?.[0];
          if (file) void handleFile(file);
        }}
        onClick={() => inputRef.current?.click()}
        className={cn(
          "flex cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border border-dashed p-8 text-center transition-colors duration-200 ease-out-clinical",
          dragging ? "border-accent bg-surface-2" : "border-border bg-surface hover:bg-surface-2",
        )}
      >
        <FileUp size={20} strokeWidth={1.5} className="text-text-muted" />
        <span className="text-[13px] text-text">
          Drop a CSV here, or click to browse
        </span>
        <span className="text-[11px] text-text-muted">
          Requires the 21 CTG feature columns · up to 500 rows
        </span>
        <input
          ref={inputRef}
          type="file"
          accept=".csv,text/csv"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void handleFile(file);
            e.target.value = "";
          }}
        />
      </div>

      {fileName ? (
        <div className="text-[11px] text-text-muted tabular">
          {fileName}
          {batch.isPending ? " · classifying…" : result ? ` · ${result.n} rows` : ""}
        </div>
      ) : null}

      {error ? (
        <div
          className="flex items-start gap-2 rounded border px-3 py-2 text-xs"
          style={{ borderColor: "var(--warning)", color: "var(--warning)" }}
        >
          <TriangleAlert size={14} strokeWidth={1.5} className="mt-0.5 shrink-0" />
          <span>{error}</span>
        </div>
      ) : null}

      {result ? (
        <>
          <div className="flex flex-col gap-2">
            <SectionHeader>Class Distribution</SectionHeader>
            <div className="flex flex-wrap gap-4 rounded-lg border border-border bg-surface p-3">
              {CLASS_NAMES.map((c) => (
                <div key={c} className="flex items-center gap-2">
                  <ClassBadge label={c as ClassName} size="sm" />
                  <span className="text-[13px] tabular text-text">
                    {result.class_summary[c] ?? 0}
                  </span>
                </div>
              ))}
              <div className="ml-auto flex items-center gap-3">
                <span className="text-[11px] tabular text-text-muted">
                  {result.inference_time_ms.toFixed(1)} ms
                </span>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() =>
                    downloadResultsCsv(rows, result.predictions, featureNames, CLASS_NAMES)
                  }
                >
                  <Download size={13} strokeWidth={1.5} />
                  Download results CSV
                </Button>
              </div>
            </div>
          </div>

          <DataTable columns={columns} data={result.predictions} getRowKey={(r) => r.index} />
        </>
      ) : null}
    </div>
  );
}
