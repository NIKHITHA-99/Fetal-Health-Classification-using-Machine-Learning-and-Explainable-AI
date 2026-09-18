import { AlertTriangle } from "lucide-react";
import { AnimatedNumber } from "@/components/ui/AnimatedNumber";

interface AbstainBannerProps {
  margin: number;
  tau: number;
}

/**
 * Shown in place of the class badge when the model declines to decide.
 *
 * Uses --warning (amber), which the design system reserves for non-semantic
 * warnings; the three class colors are never used here, because the point is
 * that no class has been asserted.
 */
export function AbstainBanner({ margin, tau }: AbstainBannerProps) {
  return (
    <div
      className="flex h-[72px] w-full flex-col items-center justify-center rounded-lg border transition-colors duration-200 ease-out-clinical"
      style={{
        borderColor: "var(--warning)",
        backgroundColor: "color-mix(in srgb, var(--warning) 8%, transparent)",
      }}
    >
      <span
        className="flex items-center gap-2 text-[20px] font-semibold tracking-tightheading"
        style={{ color: "var(--warning)" }}
      >
        <AlertTriangle size={18} strokeWidth={1.5} />
        Refer to specialist
      </span>
      <span className="text-[13px] text-text-muted tabular">
        margin <AnimatedNumber value={margin} decimals={3} /> &lt; threshold{" "}
        {tau.toFixed(2)}
      </span>
    </div>
  );
}

/** The one-line rationale shown beneath the abstain banner. */
export function AbstainExplanation() {
  return (
    <p className="text-[13px] leading-relaxed text-text">
      The model&rsquo;s confidence is below the safe-decision threshold for this case:
      its two leading classes are too close to separate reliably, so it declines to
      classify and refers the reading for specialist review.
    </p>
  );
}

interface MarginReadoutProps {
  margin: number;
  tau: number;
  calibratedConfidence: number;
}

/** Compact margin/confidence readout shown under the class badge when covered. */
export function MarginReadout({ margin, tau, calibratedConfidence }: MarginReadoutProps) {
  return (
    <div className="flex items-center justify-center gap-3 text-[11px] text-text-muted tabular">
      <span>
        margin <span className="text-text">{margin.toFixed(3)}</span>
      </span>
      <span className="text-border">|</span>
      <span>
        calibrated <span className="text-text">{(calibratedConfidence * 100).toFixed(1)}%</span>
      </span>
      <span className="text-border">|</span>
      <span>
        threshold <span className="text-text">{tau.toFixed(2)}</span>
      </span>
    </div>
  );
}
