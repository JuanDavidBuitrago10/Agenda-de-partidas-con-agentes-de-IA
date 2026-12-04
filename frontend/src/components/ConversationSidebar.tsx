import { MessageSquare, Plus, Trash2 } from "lucide-react";
import type { AsyncState } from "../hooks/useAsync";
import { formatDate, plural } from "../lib/time";
import type { ConversationSummary } from "../types";
import { Button } from "./ui/Button";

interface Props {
  conversations: AsyncState<ConversationSummary[]>;
  currentId: string | null;
  disabled: boolean;
  onOpen: (id: string | null) => void;
  onDelete: (id: string) => void;
}

/** Saved conversations, newest first, to resume one (GET /conversations). */
export function ConversationSidebar({ conversations, currentId, disabled, onOpen, onDelete }: Props) {
  return (
    <nav
      id="conversations"
      aria-label="Conversaciones anteriores"
      className="flex h-full w-72 max-w-[85vw] shrink-0 flex-col border-r border-border bg-surface-muted"
    >
      <div className="p-3">
        <Button className="w-full" onClick={() => onOpen(null)} disabled={disabled}>
          <Plus className="size-4" aria-hidden />
          Nueva conversación
        </Button>
      </div>
      <h2 className="px-4 pb-2 text-xs font-semibold tracking-wide text-text-muted uppercase">
        Conversaciones
      </h2>
      <ul className="flex-1 space-y-1 overflow-y-auto px-2 pb-3">
        {conversations.status === "loading" && <li className="px-2 text-sm text-text-muted">Cargando…</li>}
        {conversations.status === "error" && (
          <li className="px-2 text-sm text-red-600 dark:text-red-400">
            No se pudo cargar la lista: {conversations.error}
          </li>
        )}
        {conversations.status === "ready" && conversations.data.length === 0 && (
          <li className="px-2 text-sm text-text-muted">Aún no hay conversaciones guardadas.</li>
        )}
        {conversations.status === "ready" &&
          conversations.data.map((c) => {
            const current = c.id === currentId;
            return (
              <li key={c.id} className="group relative">
                <button
                  type="button"
                  title={c.title}
                  disabled={disabled}
                  aria-current={current}
                  onClick={() => onOpen(c.id)}
                  className={`flex w-full items-start gap-2 rounded-lg py-2 pr-9 pl-2 text-left transition-colors disabled:cursor-not-allowed ${
                    current ? "bg-primary-soft text-primary-text" : "text-text hover:bg-primary-soft/60"
                  }`}
                >
                  <MessageSquare className="mt-0.5 size-4 shrink-0" aria-hidden />
                  <span className="min-w-0">
                    <span className="block truncate text-sm font-medium">{c.title}</span>
                    <span className="block text-xs text-text-muted">
                      {formatDate(c.updated_at)} · {plural(c.messages, "mensaje")}
                    </span>
                  </span>
                </button>
                <button
                  type="button"
                  title="Borrar conversación"
                  aria-label={`Borrar conversación: ${c.title}`}
                  disabled={disabled}
                  onClick={() => {
                    if (window.confirm(`¿Borrar la conversación "${c.title}"? No se puede deshacer.`)) {
                      onDelete(c.id);
                    }
                  }}
                  className="absolute top-2 right-1 rounded-md p-1.5 text-text-muted opacity-0 transition-opacity group-hover:opacity-100 hover:bg-red-100 hover:text-red-600 focus-visible:opacity-100 disabled:cursor-not-allowed dark:hover:bg-red-950 dark:hover:text-red-400"
                >
                  <Trash2 className="size-4" aria-hidden />
                </button>
              </li>
            );
          })}
      </ul>
    </nav>
  );
}
