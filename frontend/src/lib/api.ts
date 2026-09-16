import {
  useMutation,
  useQuery,
  type UseMutationResult,
  type UseQueryResult,
} from "@tanstack/react-query";

/* ------------------------------------------------------------------ */
/* Types — mirror the backend Pydantic schemas.                       */
/* ------------------------------------------------------------------ */

/** Raw CTG feature payload, keyed by the exact feature names (may contain spaces). */
export type CTGFeatures = Record<string, number>;

export type ClassName = "Normal" | "Suspect" | "Pathological";

export interface ShapItem {
  feature: string;
  value: number;
  shap_value: number;
}

export interface PredictResponse {
  predicted_class: number;
  predicted_label: ClassName;
  probabilities: Record<string, number>;
  confidence: number;
  shap_values: ShapItem[];
  base_value: number;
  inference_time_ms: number;
}

export interface BatchPrediction {
  index: number;
  predicted_class: number;
  predicted_label: ClassName;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface BatchResponse {
  n: number;
  predictions: BatchPrediction[];
  class_summary: Record<string, number>;
  inference_time_ms: number;
}

export interface ClassShap {
  class_label: ClassName;
  base_value: number;
  shap_values: ShapItem[];
}

export interface ExplainResponse {
  predicted_class: number;
  predicted_label: ClassName;
  probabilities: Record<string, number>;
  per_class: ClassShap[];
  inference_time_ms: number;
}

export interface RankedModelRow {
  model: string;
  source: string;
  accuracy: number;
  macro_f1: number;
  macro_recall: number;
  weighted_f1: number;
  macro_roc_auc_ovr: number | null;
  mcc: number;
  pathological_recall: number;
  macro_f1_ci_low: number;
  macro_f1_ci_high: number;
  pathological_recall_ci_low: number;
  pathological_recall_ci_high: number;
  mcnemar_p_vs_xgboost: number | null;
}

export interface ClassReportEntry {
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

/** Per-model report: a per-class entry per class name, plus a numeric `accuracy`. */
export type ClassificationReport = Record<string, ClassReportEntry | number>;

export interface MetricsResponse {
  n_test: number;
  baseline: string;
  ranked_table: RankedModelRow[];
  confusion_matrices: Record<string, number[][]>;
  classification_reports: Record<string, ClassificationReport>;
}

export interface FeatureRankingRow {
  feature: string;
  overall_mean_abs_shap: number;
  [key: string]: number | string;
}

export interface Top10ComparisonRow {
  rank: string;
  kernel: string;
  tree: string;
}

export interface GlobalExplainResponse {
  kernel_ranking: FeatureRankingRow[];
  tree_ranking: FeatureRankingRow[];
  top10_comparison: Top10ComparisonRow[];
  spearman_rho: number;
  spearman_p_value: number;
}

export interface ExampleCase {
  name: ClassName;
  feature_values: Record<string, number>;
  true_label: ClassName;
  predicted_label: ClassName;
  probabilities: Record<string, number>;
}

export interface ExamplesResponse {
  examples: ExampleCase[];
}

export interface FeatureMeta {
  name: string;
  label: string;
  description: string;
  unit: string;
  min: number;
  max: number;
  median: number;
  group: string;
}

export interface FeaturesResponse {
  groups: string[];
  features: FeatureMeta[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_name: string;
  classes: string[];
  versions: Record<string, string>;
}

/* ------------------------------------------------------------------ */
/* Fetch client.                                                      */
/* ------------------------------------------------------------------ */

export const API_BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public detail?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail: string | undefined;
    try {
      const body = await res.json();
      detail = body?.detail ?? body?.error;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, `Request failed: ${res.status}`, detail);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/api/health"),
  features: () => request<FeaturesResponse>("/api/features"),
  examples: () => request<ExamplesResponse>("/api/examples"),
  metrics: () => request<MetricsResponse>("/api/metrics"),
  globalExplain: () => request<GlobalExplainResponse>("/api/explain/global"),
  predict: (features: CTGFeatures) =>
    request<PredictResponse>("/api/predict", {
      method: "POST",
      body: JSON.stringify(features),
    }),
  predictBatch: (samples: CTGFeatures[]) =>
    request<BatchResponse>("/api/predict/batch", {
      method: "POST",
      body: JSON.stringify({ samples }),
    }),
  explain: (features: CTGFeatures) =>
    request<ExplainResponse>("/api/explain", {
      method: "POST",
      body: JSON.stringify(features),
    }),
};

/* ------------------------------------------------------------------ */
/* TanStack Query hooks.                                              */
/* ------------------------------------------------------------------ */

export const queryKeys = {
  health: ["health"] as const,
  features: ["features"] as const,
  examples: ["examples"] as const,
  metrics: ["metrics"] as const,
  globalExplain: ["global-explain"] as const,
};

export function useHealth(): UseQueryResult<HealthResponse, ApiError> {
  return useQuery({
    queryKey: queryKeys.health,
    queryFn: api.health,
    refetchInterval: 5000,
    refetchIntervalInBackground: true,
    retry: false,
    staleTime: 0,
  });
}

export function useFeatures(): UseQueryResult<FeaturesResponse, ApiError> {
  return useQuery({
    queryKey: queryKeys.features,
    queryFn: api.features,
    staleTime: Infinity,
  });
}

export function useExamples(): UseQueryResult<ExamplesResponse, ApiError> {
  return useQuery({
    queryKey: queryKeys.examples,
    queryFn: api.examples,
    staleTime: Infinity,
  });
}

export function useMetrics(): UseQueryResult<MetricsResponse, ApiError> {
  return useQuery({
    queryKey: queryKeys.metrics,
    queryFn: api.metrics,
    staleTime: Infinity,
  });
}

export function useGlobalExplain(): UseQueryResult<GlobalExplainResponse, ApiError> {
  return useQuery({
    queryKey: queryKeys.globalExplain,
    queryFn: api.globalExplain,
    staleTime: Infinity,
  });
}

export function usePredict(): UseMutationResult<PredictResponse, ApiError, CTGFeatures> {
  return useMutation({ mutationFn: api.predict });
}

export function useBatchPredict(): UseMutationResult<BatchResponse, ApiError, CTGFeatures[]> {
  return useMutation({ mutationFn: api.predictBatch });
}

export function useExplain(): UseMutationResult<ExplainResponse, ApiError, CTGFeatures> {
  return useMutation({ mutationFn: api.explain });
}
