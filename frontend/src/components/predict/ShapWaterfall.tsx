import {
  Bar,
  BarChart,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from "recharts";
import type { ShapItem } from "@/lib/api";

const MONO = '"JetBrains Mono", ui-monospace, monospace';
const NEG_COLOR = "var(--text-muted)";

interface ShapWaterfallProps {
  items: ShapItem[];
  classColor: string;
  baseValue: number;
  featureLabels: Record<string, string>;
}

interface Row {
  label: string;
  shap: number;
}

export function ShapWaterfall({ items, classColor, baseValue, featureLabels }: ShapWaterfallProps) {
  const top = [...items]
    .sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value))
    .slice(0, 10);

  // Ascending so the largest |SHAP| renders at the top (Recharts stacks index 0 at bottom).
  const data: Row[] = [...top]
    .sort((a, b) => Math.abs(a.shap_value) - Math.abs(b.shap_value))
    .map((it) => ({ label: featureLabels[it.feature] ?? it.feature, shap: it.shap_value }));

  const maxAbs = Math.max(...data.map((d) => Math.abs(d.shap)), 0.0001);
  const domain = [-maxAbs * 1.3, maxAbs * 1.3];

  const renderValue = (props: {
    x?: string | number;
    y?: string | number;
    width?: string | number;
    height?: string | number;
    value?: string | number;
  }) => {
    const x = Number(props.x ?? 0);
    const y = Number(props.y ?? 0);
    const width = Number(props.width ?? 0);
    const height = Number(props.height ?? 0);
    const value = Number(props.value ?? 0);
    const positive = value >= 0;
    const tx = positive ? x + width + 4 : x - 4;
    return (
      <text
        x={tx}
        y={y + height / 2}
        dy={3}
        textAnchor={positive ? "start" : "end"}
        fontFamily={MONO}
        fontSize={10}
        fill="var(--text-muted)"
      >
        {positive ? "+" : ""}
        {value.toFixed(3)}
      </text>
    );
  };

  return (
    <div className="flex flex-col gap-1">
      <ResponsiveContainer width="100%" height={data.length * 26 + 16}>
        <BarChart layout="vertical" data={data} margin={{ top: 4, right: 40, bottom: 4, left: 4 }}>
          <XAxis type="number" domain={domain} hide />
          <YAxis
            type="category"
            dataKey="label"
            width={168}
            axisLine={false}
            tickLine={false}
            tick={{ fill: "var(--text)", fontFamily: MONO, fontSize: 11 }}
          />
          <ReferenceLine x={0} stroke="var(--border)" />
          <Bar dataKey="shap" barSize={12} isAnimationActive animationDuration={200}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.shap >= 0 ? classColor : NEG_COLOR} />
            ))}
            <LabelList dataKey="shap" content={renderValue} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="px-1 text-[10px] text-text-muted tabular">
        vertical line = base value E[f] = {baseValue.toFixed(3)} · bars are per-feature contributions
      </div>
    </div>
  );
}
