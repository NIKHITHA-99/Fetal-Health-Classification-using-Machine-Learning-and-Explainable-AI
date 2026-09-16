import { useEffect } from "react";

interface PageHeaderProps {
  title: string;
  description?: string;
}

/** Top-left page heading (no hero, no oversized centered text). Sets document title. */
export function PageHeader({ title, description }: PageHeaderProps) {
  useEffect(() => {
    document.title = `${title} — Fetal Health CTG`;
  }, [title]);

  return (
    <div className="mb-6 flex flex-col gap-1">
      <h1 className="text-lg font-semibold tracking-tightheading text-text">{title}</h1>
      {description ? <p className="text-xs text-text-muted">{description}</p> : null}
    </div>
  );
}
