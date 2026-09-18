import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, XAxis, YAxis } from "recharts";
import type { ClassName } from "@/lib/api";
import { CLASS_COLOR, CLASS_NAMES } from "@/lib/classColors";

const MONO = '"JetBrains Mono", ui-monospace, monospace';

interface ProbabilityBarsProps {
  probabilities: Record<string, number> | null;
}

export function ProbabilityBars({ probabilities }: ProbabilityBarsProps) {
  const data = CLASS_NAMES.map((c) => ({
    name: c as ClassName,
    p: probabilities ? (probabilities[c] ?? 0) : 0,
  }));

  return (
    <ResponsiveContainer width="100%" height={112}>
      <BarChart layout="vertical" data={data} margin={{ top: 4, right: 44, bottom: 4, left: 4 }}>
        <XAxis type="number" domain={[0, 1]} hide />
        <YAxis
          type="category"
          dataKey="name"
          width={92}
          axisLine={false}
          tickLine={false}
          tick={{ fill: "var(--text-muted)", fontFamily: MONO, fontSize: 11 }}
        />
        <Bar dataKey="p" barSize={18} radius={[0, 2, 2, 0]} isAnimationActive animationDuration={200}>
          {data.map((d) => (
            <Cell key={d.name} fill={CLASS_COLOR[d.name]} />
          ))}
          <LabelList
            dataKey="p"
            position="right"
            formatter={(v: number) => `${(v * 100).toFixed(1)}%`}
            style={{ fill: "var(--text)", fontFamily: MONO, fontSize: 11 }}
          />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
