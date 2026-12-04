import { Wrench } from "lucide-react";
import type { ToolUse } from "../types";
import { Tip } from "./ui/Tip";

/** The tools the agent used for an answer, with how many results each one gave. */
export function ToolTags({ tools }: { tools: ToolUse[] }) {
  if (!tools.length) return null;
  return (
    <div className="mt-2 flex flex-wrap gap-1.5">
      {tools.map((tool, i) => {
        const args = Object.entries(tool.arguments ?? {})
          .map(([key, value]) => `${key}=${JSON.stringify(value)}`)
          .join(", ");
        const label = tool.error ? `Error: ${tool.error}` : `${tool.results ?? "?"} resultado(s)`;
        return (
          <Tip key={i} label={label}>
            <span
              tabIndex={0}
              className={`inline-flex max-w-full items-center gap-1 truncate rounded-md border px-1.5 py-0.5 font-mono text-[11px] ${
                tool.error
                  ? "border-red-300 text-red-600 dark:border-red-800 dark:text-red-400"
                  : "border-border text-text-muted"
              }`}
            >
              <Wrench className="size-3 shrink-0" aria-hidden />
              <span className="truncate">
                {tool.name}({args})
              </span>
            </span>
          </Tip>
        );
      })}
    </div>
  );
}
