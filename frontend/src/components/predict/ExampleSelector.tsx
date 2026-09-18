import { RotateCcw } from "lucide-react";
import type { ClassName, ExampleCase } from "@/lib/api";
import { Button } from "@/components/ui/Button";
import { SegmentedControl } from "@/components/ui/SegmentedControl";

export type InputMode = ClassName | "Custom";

interface ExampleSelectorProps {
  mode: InputMode;
  examples: ExampleCase[];
  onSelectExample: (example: ExampleCase) => void;
  onReset: () => void;
}

const ORDER: ClassName[] = ["Normal", "Suspect", "Pathological"];

export function ExampleSelector({ mode, examples, onSelectExample, onReset }: ExampleSelectorProps) {
  const options = [
    ...ORDER.map((c) => ({ value: c as InputMode, label: c })),
    { value: "Custom" as InputMode, label: "Custom" },
  ];

  return (
    <div className="flex items-center justify-between gap-3">
      <SegmentedControl<InputMode>
        options={options}
        value={mode}
        onChange={(v) => {
          if (v === "Custom") return;
          const ex = examples.find((e) => e.name === v);
          if (ex) onSelectExample(ex);
        }}
      />
      <Button variant="ghost" size="sm" onClick={onReset}>
        <RotateCcw size={13} strokeWidth={1.5} />
        Reset to median
      </Button>
    </div>
  );
}
