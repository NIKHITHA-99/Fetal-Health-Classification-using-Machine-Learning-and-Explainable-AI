import { Moon, Sun } from "lucide-react";
import { useHealth } from "@/lib/api";
import { useTheme } from "@/components/theme/ThemeProvider";
import { HealthIndicator } from "./HealthIndicator";
import { cn } from "@/lib/utils";

export function TopBar() {
  const { theme, toggleTheme } = useTheme();
  const { data, isSuccess } = useHealth();
  const modelName = isSuccess && data?.model_name ? data.model_name : "—";

  return (
    <header className="h-14 shrink-0 border-b border-border bg-surface flex items-center justify-between px-5">
      <div className="flex items-center gap-3">
        <span className="text-[13px] font-semibold tracking-tightheading text-text">
          Cardiotocography Classifier
        </span>
      </div>

      <div className="flex items-center gap-4">
        <HealthIndicator />

        <div className="flex items-center gap-2 rounded border border-border bg-surface-2 px-2 py-1">
          <span className="text-[10px] uppercase tracking-section text-text-muted">
            Model
          </span>
          <span className="text-xs text-text tabular">{modelName}</span>
        </div>

        <button
          type="button"
          onClick={toggleTheme}
          aria-label="Toggle theme"
          className={cn(
            "flex h-8 w-8 items-center justify-center rounded border border-border",
            "text-text-muted hover:text-text hover:bg-surface-2",
            "transition-colors duration-200 ease-out-clinical",
          )}
        >
          {theme === "dark" ? (
            <Sun size={16} strokeWidth={1.5} />
          ) : (
            <Moon size={16} strokeWidth={1.5} />
          )}
        </button>
      </div>
    </header>
  );
}
