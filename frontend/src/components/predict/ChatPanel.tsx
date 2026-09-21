import { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronRight, MessageSquare } from "lucide-react";
import {
  useChat,
  type CalibratedPredictResponse,
  type ChatCaseContext,
  type ChatMessage,
  type CounterfactualItem,
  type CTGFeatures,
} from "@/lib/api";
import { Button } from "@/components/ui/Button";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { cn } from "@/lib/utils";

interface ChatPanelProps {
  values: CTGFeatures;
  predict: CalibratedPredictResponse;
  counterfactual: CounterfactualItem | null;
  featureLabels: Record<string, string>;
}

const TOP_SHAP_N = 5;

function buildCase(
  predict: CalibratedPredictResponse,
  counterfactual: CounterfactualItem | null,
): ChatCaseContext {
  const top = [...predict.shap_values]
    .sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value))
    .slice(0, TOP_SHAP_N)
    .map((s) => ({
      feature: s.feature,
      value: s.value,
      shap_value: s.shap_value,
      direction: (s.shap_value >= 0 ? "toward" : "against") as "toward" | "against",
    }));

  return {
    predicted_class: predict.predicted_class,
    predicted_label: predict.predicted_label,
    calibrated_probabilities: predict.calibrated_probabilities,
    margin: predict.margin,
    abstain: predict.abstain,
    tau: predict.tau,
    top_shap: top,
    counterfactual,
  };
}

/** Monospace any number the assistant quotes, so it matches the rest of the UI. */
function withMonoNumerals(text: string) {
  const parts = text.split(/(-?\d+(?:\.\d+)?%?)/g);
  return parts.map((p, i) =>
    /^-?\d+(\.\d+)?%?$/.test(p) ? (
      <span key={i} className="tabular">
        {p}
      </span>
    ) : (
      <span key={i}>{p}</span>
    ),
  );
}

function Bubble({ msg }: { msg: ChatMessage }) {
  const isUser = msg.role === "user";
  return (
    <div className={cn("flex", isUser ? "justify-end" : "justify-start")}>
      <div
        className={cn(
          "max-w-[85%] rounded-lg border px-3 py-2 text-[13px] leading-relaxed whitespace-pre-wrap",
          isUser
            ? "border-border bg-surface-2 text-text"
            : "border-border bg-surface text-text",
        )}
      >
        {isUser ? msg.content : withMonoNumerals(msg.content)}
      </div>
    </div>
  );
}

/**
 * "Ask about this result" — a local-only explanation assistant.
 *
 * Every message carries the model output this page is already displaying, so
 * the assistant can only describe what is on screen. It explains; it does not
 * advise. Runs against a local Ollama server; nothing leaves the machine.
 */
export function ChatPanel({ values, predict, counterfactual }: ChatPanelProps) {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const [thread, setThread] = useState<ChatMessage[]>([]);
  const [unavailable, setUnavailable] = useState(false);
  const chat = useChat();
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open) endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [thread, chat.isPending, open]);

  const starters = [
    "Why this classification?",
    "What does the top feature mean?",
    "Why this confidence level?",
    ...(predict.abstain ? ["Why refer to a specialist?"] : []),
  ];

  const send = (content: string) => {
    const text = content.trim();
    if (!text || chat.isPending) return;
    const next: ChatMessage[] = [...thread, { role: "user", content: text }];
    setThread(next);
    setInput("");
    chat.mutate(
      { features: values, case: buildCase(predict, counterfactual), messages: next },
      {
        onSuccess: (res) => {
          setUnavailable(!res.ollama_available);
          setThread((t) => [...t, { role: "assistant", content: res.reply }]);
        },
        onError: () => {
          setThread((t) => [
            ...t,
            {
              role: "assistant",
              content:
                "The request failed. Check that the API is running, then try again.",
            },
          ]);
        },
      },
    );
  };

  const Chevron = open ? ChevronDown : ChevronRight;

  return (
    <div className="flex flex-col gap-2 border-t border-border pt-4">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-1.5 text-left"
      >
        <Chevron size={13} strokeWidth={1.5} className="text-text-muted" />
        <MessageSquare size={13} strokeWidth={1.5} className="text-text-muted" />
        <SectionHeader className="flex-1">Ask about this result</SectionHeader>
      </button>

      {open ? (
        <div className="flex flex-col gap-3">
          <p className="text-xs leading-relaxed text-text-muted">
            Explains this case&rsquo;s model output in plain language. Runs on a local
            Ollama server &mdash; nothing leaves this machine.
          </p>

          {unavailable ? (
            <div
              className="rounded border px-3 py-2 text-xs leading-relaxed"
              style={{ borderColor: "var(--warning)", color: "var(--warning)" }}
            >
              The local assistant (Ollama) isn&rsquo;t running. Start it with{" "}
              <span className="tabular">ollama serve</span> to enable explanations.
            </div>
          ) : null}

          {thread.length === 0 ? (
            <div className="flex flex-wrap gap-1.5">
              {starters.map((s) => (
                <Button
                  key={s}
                  size="sm"
                  variant="outline"
                  onClick={() => send(s)}
                  disabled={chat.isPending}
                >
                  {s}
                </Button>
              ))}
            </div>
          ) : null}

          {thread.length > 0 ? (
            <div className="flex max-h-[420px] flex-col gap-2 overflow-y-auto">
              {thread.map((m, i) => (
                <Bubble key={i} msg={m} />
              ))}
              {chat.isPending ? (
                <div className="flex justify-start">
                  <div className="rounded-lg border border-border bg-surface px-3 py-2 text-[13px] text-text-muted">
                    thinking&hellip;
                  </div>
                </div>
              ) : null}
              <div ref={endRef} />
            </div>
          ) : null}

          <div className="flex items-center gap-2">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send(input);
                }
              }}
              placeholder="Ask about this result…"
              disabled={chat.isPending}
              className="h-8 flex-1 rounded border border-border bg-surface-2 px-2 text-[13px] text-text placeholder:text-text-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent disabled:opacity-50"
            />
            <Button
              size="sm"
              variant="outline"
              onClick={() => send(input)}
              disabled={chat.isPending || !input.trim()}
            >
              {chat.isPending ? "Thinking…" : "Send"}
            </Button>
          </div>

          <p className="border-t border-border pt-2 text-[11px] text-text-muted">
            Explains model output only. Not medical advice.
          </p>
        </div>
      ) : null}
    </div>
  );
}
