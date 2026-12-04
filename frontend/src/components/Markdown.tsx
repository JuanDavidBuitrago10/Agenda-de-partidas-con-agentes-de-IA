import { Check, Copy } from "lucide-react";
import { type ComponentProps, isValidElement, memo, useState } from "react";
import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";
import { MINUTE_SCHEME, parseMinuteHref, withMinuteLinks } from "../lib/citations";
import { MinuteLink } from "./MinuteLink";

const LANGUAGE_NAMES: Record<string, string> = {
  sql: "SQL",
  json: "JSON",
  bash: "Bash",
  sh: "Shell",
  shell: "Shell",
  http: "HTTP",
  csharp: "C#",
  cs: "C#",
  ts: "TypeScript",
  typescript: "TypeScript",
  js: "JavaScript",
  javascript: "JavaScript",
  py: "Python",
  python: "Python",
  xml: "XML",
  yaml: "YAML",
  yml: "YAML",
};

/** The language of a fenced block, from the `language-x` class react-markdown puts on <code>. */
function languageOf(children: React.ReactNode): string | null {
  if (!isValidElement<{ className?: string }>(children)) return null;
  const match = /language-([\w#+-]+)/.exec(children.props.className ?? "");
  const name = match?.[1];
  if (!name) return null;
  return LANGUAGE_NAMES[name.toLowerCase()] ?? name;
}

function CodeBlock({ children, ...props }: ComponentProps<"pre">) {
  const [copied, setCopied] = useState<"yes" | "no" | null>(null);
  const language = languageOf(children);
  const copy = async (event: React.MouseEvent<HTMLButtonElement>) => {
    const code = event.currentTarget.closest(".code-block")?.querySelector("code")?.textContent ?? "";
    try {
      await navigator.clipboard.writeText(code); // needs a secure context; 127.0.0.1 is one
      setCopied("yes");
    } catch {
      setCopied("no");
    }
    setTimeout(() => setCopied(null), 1500);
  };
  return (
    <div className="code-block not-prose my-4 overflow-hidden rounded-lg border border-zinc-700/60 bg-zinc-900 dark:bg-zinc-950">
      {/* Always visible: hiding it until hover made people miss that the code can be copied. */}
      <div className="flex items-center justify-between border-b border-zinc-700/60 bg-zinc-800/70 px-3 py-1.5 text-xs text-zinc-300 dark:bg-zinc-900">
        <span className="font-mono">{language ?? "Código"}</span>
        <button
          type="button"
          onClick={copy}
          className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-zinc-300 transition hover:bg-zinc-700 hover:text-white"
        >
          {copied === "yes" ? <Check className="size-3.5" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
          {copied === "yes" ? "Copiado" : copied === "no" ? "No se pudo copiar" : "Copiar"}
        </button>
      </div>
      <pre {...props} className="overflow-x-auto p-4 text-[13px] leading-relaxed text-zinc-100">
        {children}
      </pre>
    </div>
  );
}

// react-markdown escapes the text and drops raw HTML, so an answer cannot inject markup.
// Only the `minuto:` scheme is let through, for the cited minutes.
const urlTransform = (url: string) => (url.startsWith(MINUTE_SCHEME) ? url : defaultUrlTransform(url));

const components: ComponentProps<typeof ReactMarkdown>["components"] = {
  a: ({ href = "", children, node: _node, ...props }) => {
    const minute = parseMinuteHref(href);
    if (minute) return <MinuteLink meetingId={minute.meetingId} time={minute.time} />;
    return (
      <a href={href} target="_blank" rel="noopener" {...props}>
        {children}
      </a>
    );
  },
  pre: ({ node: _node, ...props }) => <CodeBlock {...props} />,
  table: ({ node: _node, ...props }) => (
    <div className="overflow-x-auto">
      <table {...props} />
    </div>
  ),
};

/** An answer of the agent in Markdown, with the cited minutes linked to the video. */
export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <div className="markdown prose prose-sm max-w-none prose-code:before:content-none prose-code:after:content-none">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        // Only fences the agent labels (```sql) get colors: guessing the language of an
        // unlabeled block often paints prose or logs wrongly.
        rehypePlugins={[[rehypeHighlight, { detect: false }]]} components={components} urlTransform={urlTransform}>
        {withMinuteLinks(text)}
      </ReactMarkdown>
    </div>
  );
});
