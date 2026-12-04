import { Dialog, VisuallyHidden } from "radix-ui";
import type { ReactNode } from "react";

interface Props {
  side: "left" | "right";
  title: string;
  open: boolean;
  overlay: boolean;
  onClose: () => void;
  children: ReactNode;
}

/**
 * A side panel. On wide screens it sits next to the chat; on narrow ones it opens over
 * the chat (Radix Dialog: backdrop, Escape and focus trap), because opening it was the
 * person's choice and the chat would not fit beside it.
 */
export function SidePanel({ side, title, open, overlay, onClose, children }: Props) {
  if (!overlay) return open ? children : null;
  return (
    <Dialog.Root open={open} onOpenChange={(next) => !next && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/40 backdrop-blur-[1px]" />
        <Dialog.Content
          aria-describedby={undefined}
          className={`fixed inset-y-0 z-50 flex shadow-2xl outline-none ${side === "left" ? "left-0" : "right-0"}`}
        >
          <VisuallyHidden.Root asChild>
            <Dialog.Title>{title}</Dialog.Title>
          </VisuallyHidden.Root>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
