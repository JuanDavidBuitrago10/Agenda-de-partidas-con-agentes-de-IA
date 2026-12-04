import { SendHorizontal } from "lucide-react";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { Button } from "./ui/Button";

/** The question box, at the bottom. Enter sends; Shift+Enter adds a line. */
export function ChatInput({ busy, onSend }: { busy: boolean; onSend: (question: string) => void }) {
  const [question, setQuestion] = useState("");
  const field = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!busy) field.current?.focus();
  }, [busy]);

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    const text = question.trim();
    if (!text || busy) return;
    setQuestion("");
    onSend(text);
  };

  return (
    <form onSubmit={submit} className="shrink-0 border-t border-border bg-surface px-4 py-3">
      <div className="mx-auto flex max-w-3xl items-end gap-2 rounded-xl border border-border bg-surface-muted p-2 focus-within:border-primary">
        <label htmlFor="question" className="sr-only">
          Pregunta
        </label>
        <textarea
          id="question"
          ref={field}
          rows={2}
          maxLength={4000}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
          placeholder="Pregunta sobre las historias… (Enter para enviar)"
          className="max-h-48 flex-1 resize-none bg-transparent px-2 py-1 text-text outline-none placeholder:text-text-muted"
        />
        <Button type="submit" disabled={busy || !question.trim()}>
          <SendHorizontal className="size-4" aria-hidden />
          Enviar
        </Button>
      </div>
    </form>
  );
}
