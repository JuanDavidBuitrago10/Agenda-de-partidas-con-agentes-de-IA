import { ChevronDown, Wrench } from "lucide-react";
import { Collapsible } from "radix-ui";
import type { ToolUse } from "../types";

function describe(tool: ToolUse): string {
  if (tool.error) return `Error: ${tool.error}`;
  const count = tool.results ?? null;
  return count === null ? "sin resultados" : `${count} resultado${count === 1 ? "" : "s"}`;
}

/**
 * The tools the agent ran for one answer, folded under "N herramientas ejecutadas"
 * so they do not get in the way of the text. Each answer has its own.
 */
export function ToolCalls({ tools }: { tools: ToolUse[] }) {
  if (!tools.length) return null;
  const label = `${tools.length} herramienta${tools.length === 1 ? "" : "s"} ejecutada${tools.length === 1 ? "" : "s"}`;
  return (
    <Collapsible.Root className="mb-2">
      <Collapsible.Trigger className="group inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-text-muted transition-colors hover:bg-primary-soft hover:text-primary-text focus-visible:outline-2 focus-visible:outline-primary data-[state=open]:text-primary-text">
        <Wrench className="size-3.5" aria-hidden />
        {label}
        <ChevronDown className="size-3.5 transition-transform group-data-[state=open]:rotate-180" aria-hidden />
      </Collapsible.Trigger>
      <Collapsible.Content>
        <ul className="mt-1 ml-2 space-y-1 border-l-2 border-border pl-3">
          {tools.map((tool, i) => {
            const args = Object.entries(tool.arguments ?? {})
              .map(([key, value]) => `${key}=${JSON.stringify(value)}`)
              .join(", ");
            return (
              <li key={i} className="font-mono text-[11px] leading-5">
                <span className={tool.error ? "text-red-600 dark:text-red-400" : "text-text"}>
                  {tool.name}
                </span>
                <span className="text-text-muted">({args})</span>
                <span className={`ml-2 font-sans ${tool.error ? "text-red-600 dark:text-red-400" : "text-text-muted"}`}>
                  → {describe(tool)}
                </span>
              </li>
            );
          })}
        </ul>
      </Collapsible.Content>
    </Collapsible.Root>
  );
}
