import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

interface SectionHeaderProps {
  children: ReactNode;
  className?: string;
  /** Optional right-aligned adornment (e.g. a count or action). */
  aside?: ReactNode;
}

/** 11px uppercase, 0.08em tracking, muted. The standard section label. */
export function SectionHeader({ children, className, aside }: SectionHeaderProps) {
  return (
    <div className={cn("flex items-center justify-between", className)}>
      <span className="text-section uppercase font-medium text-text-muted">
        {children}
      </span>
      {aside ? <span className="text-text-muted">{aside}</span> : null}
    </div>
  );
}
