import { animate } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { cn } from "@/lib/utils";

interface AnimatedNumberProps {
  value: number;
  decimals?: number;
  className?: string;
  /** Optional multiplier for display (e.g. 100 to show a probability as a percentage). */
  scale?: number;
}

/**
 * Count-up on value change only. 500ms clinical ease-out. No entrance animation:
 * the first render lands on the final value immediately.
 */
export function AnimatedNumber({ value, decimals = 0, className, scale = 1 }: AnimatedNumberProps) {
  const [display, setDisplay] = useState(value * scale);
  const prev = useRef(value * scale);
  const mounted = useRef(false);

  useEffect(() => {
    const target = value * scale;
    if (!mounted.current) {
      mounted.current = true;
      prev.current = target;
      setDisplay(target);
      return;
    }
    const controls = animate(prev.current, target, {
      duration: 0.5,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (v) => setDisplay(v),
    });
    prev.current = target;
    return () => controls.stop();
  }, [value, scale]);

  return (
    <span className={cn("tabular", className)}>{display.toFixed(decimals)}</span>
  );
}
