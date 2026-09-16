import { useHealth } from "@/lib/api";

/**
 * Live API health indicator: a 6px dot, teal when healthy. Polls /api/health.
 * Unhealthy/connecting uses the muted color (never a semantic color — those are
 * reserved for class identity).
 */
export function HealthIndicator() {
  const { data, isSuccess, isLoading } = useHealth();
  const healthy = isSuccess && data?.status === "ok" && data.model_loaded;

  const label = healthy ? "Connected" : isLoading ? "Connecting" : "Offline";
  const color = healthy ? "var(--accent)" : "var(--text-muted)";

  return (
    <div className="flex items-center gap-2">
      <span
        className="inline-block rounded-full transition-colors duration-200 ease-out-clinical"
        style={{ width: 6, height: 6, backgroundColor: color }}
      />
      <span className="text-xs text-text-muted">{label}</span>
    </div>
  );
}
