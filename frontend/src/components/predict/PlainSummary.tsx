import type { ClassName, ShapItem } from "@/lib/api";

interface PlainSummaryProps {
  items: ShapItem[];
  predictedLabel: ClassName;
  featureLabels: Record<string, string>;
}

function fmtValue(v: number): string {
  if (Number.isInteger(v)) return String(v);
  return v.toFixed(3).replace(/\.?0+$/, (m) => (m.includes(".") ? "" : m));
}

/** One sentence naming the top three contributors with direction. */
export function PlainSummary({ items, predictedLabel, featureLabels }: PlainSummaryProps) {
  const top = [...items]
    .sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value))
    .slice(0, 3);

  if (top.length === 0) return null;

  const parts = top.map((it) => {
    const label = (featureLabels[it.feature] ?? it.feature).toLowerCase();
    const dir = it.shap_value >= 0 ? "toward" : "against";
    return { text: `${label} (${fmtValue(it.value)})`, dir };
  });

  const allToward = parts.every((p) => p.dir === "toward");
  const namesText =
    parts.length === 1
      ? parts[0].text
      : `${parts.slice(0, -1).map((p) => p.text).join(", ")} and ${parts[parts.length - 1].text}`;

  return (
    <p className="text-[13px] leading-relaxed text-text">
      {allToward ? (
        <>
          {capitalize(namesText)} are the strongest signals toward{" "}
          <span className="font-medium">{predictedLabel}</span>.
        </>
      ) : (
        <>
          The strongest influences on this <span className="font-medium">{predictedLabel}</span>{" "}
          classification are{" "}
          {parts.map((p, i) => (
            <span key={i}>
              {i > 0 ? (i === parts.length - 1 ? " and " : ", ") : ""}
              {p.text} ({p.dir})
            </span>
          ))}
          .
        </>
      )}
    </p>
  );
}

function capitalize(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}
