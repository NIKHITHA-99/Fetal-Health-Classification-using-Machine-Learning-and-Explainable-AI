import * as SliderPrimitive from "@radix-ui/react-slider";
import { forwardRef } from "react";
import { cn } from "@/lib/utils";

interface SliderProps
  extends React.ComponentPropsWithoutRef<typeof SliderPrimitive.Root> {
  /** Optional CSS color for the filled range + thumb (e.g. a class color). */
  accentColor?: string;
}

export const Slider = forwardRef<
  React.ElementRef<typeof SliderPrimitive.Root>,
  SliderProps
>(({ className, accentColor, ...props }, ref) => {
  const color = accentColor ?? "var(--accent)";
  return (
    <SliderPrimitive.Root
      ref={ref}
      className={cn("relative flex w-full touch-none select-none items-center", className)}
      {...props}
    >
      <SliderPrimitive.Track className="relative h-1 w-full grow overflow-hidden rounded-full bg-border">
        <SliderPrimitive.Range
          className="absolute h-full rounded-full transition-colors duration-200 ease-out-clinical"
          style={{ backgroundColor: color }}
        />
      </SliderPrimitive.Track>
      <SliderPrimitive.Thumb
        className="block h-3 w-3 rounded-full border-2 border-bg transition-colors duration-200 ease-out-clinical focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent"
        style={{ backgroundColor: color }}
      />
    </SliderPrimitive.Root>
  );
});
Slider.displayName = "Slider";
