import { Tooltip } from "radix-ui";
import type { ReactNode } from "react";

/** A small tooltip (Radix). Needs the Tooltip.Provider that App puts around everything. */
export function Tip({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content
          sideOffset={6}
          className="z-50 max-w-xs rounded-md border border-border bg-surface px-2 py-1 text-xs text-text shadow-lg"
        >
          {label}
          <Tooltip.Arrow className="fill-border" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}
