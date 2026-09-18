import { ChevronDown } from "lucide-react";
import { useState } from "react";
import type { CTGFeatures, FeatureMeta } from "@/lib/api";
import { cn } from "@/lib/utils";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/Collapsible";
import { FeatureRow } from "./FeatureRow";

interface FeatureFormProps {
  features: FeatureMeta[];
  groups: string[];
  values: CTGFeatures;
  onChange: (feature: string, value: number) => void;
}

function Group({
  name,
  metas,
  values,
  onChange,
}: {
  name: string;
  metas: FeatureMeta[];
  values: CTGFeatures;
  onChange: (feature: string, value: number) => void;
}) {
  const [open, setOpen] = useState(true);
  return (
    <Collapsible open={open} onOpenChange={setOpen} className="border-b border-border last:border-b-0">
      <CollapsibleTrigger className="flex w-full items-center justify-between px-3 py-2 hover:bg-surface-2">
        <span className="text-section uppercase font-medium text-text-muted">{name}</span>
        <span className="flex items-center gap-2">
          <span className="text-[10px] tabular text-text-muted">{metas.length} fields</span>
          <ChevronDown
            size={14}
            strokeWidth={1.5}
            className={cn(
              "text-text-muted transition-transform duration-200 ease-out-clinical",
              open ? "rotate-0" : "-rotate-90",
            )}
          />
        </span>
      </CollapsibleTrigger>
      <CollapsibleContent className="collapsible-content overflow-hidden">
        <div className="pb-2">
          {metas.map((meta) => (
            <FeatureRow
              key={meta.name}
              meta={meta}
              value={values[meta.name]}
              onChange={(v) => onChange(meta.name, v)}
            />
          ))}
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}

export function FeatureForm({ features, groups, values, onChange }: FeatureFormProps) {
  return (
    <div className="rounded-lg border border-border bg-surface">
      {groups.map((group) => {
        const metas = features.filter((f) => f.group === group);
        if (metas.length === 0) return null;
        return (
          <Group key={group} name={group} metas={metas} values={values} onChange={onChange} />
        );
      })}
    </div>
  );
}
