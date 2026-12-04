import { Bot, Loader2 } from "lucide-react";
import { useEffect, useRef } from "react";
import type { ChatMessage } from "../hooks/useChat";
import { Markdown } from "./Markdown";
import { ToolCalls } from "./ToolCalls";

/** The conversation, in the center: the person's questions and the agent's answers in Markdown. */
export function ChatView({ messages }: { messages: ChatMessage[] }) {
  const end = useRef<HTMLDivElement>(null);
  // Braces on purpose: recent Chromium makes scrollIntoView return a Promise, and an
  // effect that returns it hands React a "cleanup" that is not a function. React then
  // crashes when the messages change (new conversation) and the whole page goes blank.
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  if (!messages.length) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 p-6 text-center text-text-muted">
        <Bot className="size-10 text-primary" aria-hidden />
        <p className="max-w-md">
          Pregunta, por ejemplo, qué casos de prueba tiene una historia o qué quedó pendiente.
        </p>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto" aria-live="polite">
      <div className="mx-auto flex max-w-3xl flex-col gap-6 px-4 py-6">
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="user-bubble self-end rounded-2xl bg-primary px-4 py-2 whitespace-pre-wrap text-white">
              {m.text}
            </div>
          ) : (
            <div key={i} className="flex gap-3">
              <Bot className="mt-1 size-6 shrink-0 text-primary" aria-hidden />
              <div className="min-w-0 flex-1">
                <ToolCalls tools={m.tools} />
                {m.failed ? (
                  <p className="text-red-600 dark:text-red-400">{m.text}</p>
                ) : m.text ? (
                  <Markdown text={m.text} />
                ) : (
                  <Loader2 className="mt-1.5 size-5 animate-spin text-text-muted" aria-label="Pensando" />
                )}
              </div>
            </div>
          ),
        )}
        <div ref={end} />
      </div>
    </div>
  );
}
