import { Check, Copy } from "lucide-react";
import { type ComponentProps, memo, useState } from "react";
import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import { MINUTE_SCHEME, parseMinuteHref, withMinuteLinks } from "../lib/citations";
import { MinuteLink } from "./MinuteLink";

function CodeBlock({ children, ...props }: ComponentProps<"pre">) {
  const [copied, setCopied] = useState<"yes" | "no" | null>(null);
  const copy = async (event: React.MouseEvent<HTMLButtonElement>) => {
    const code = event.currentTarget.parentElement?.querySelector("code")?.textContent ?? "";
    try {
      await navigator.clipboard.writeText(code); // needs a secure context; 127.0.0.1 is one
      setCopied("yes");
    } catch {
      setCopied("no");
    }
    setTimeout(() => setCopied(null), 1500);
  };
  return (
    <div className="group relative">
      <button
        type="button"
        onClick={copy}
        className="absolute top-2 right-2 inline-flex items-center gap-1 rounded-md bg-zinc-700/80 px-2 py-1 text-xs text-white opacity-0 transition group-hover:opacity-100 focus:opacity-100"
      >
        {copied === "yes" ? <Check className="size-3" /> : <Copy className="size-3" />}
        {copied === "yes" ? "Copiado" : copied === "no" ? "No se pudo copiar" : "Copiar"}
      </button>
      <pre {...props}>{children}</pre>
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
    <div className="markdown prose prose-sm max-w-none prose-code:before:content-none prose-code:after:content-none prose-pre:bg-zinc-900 prose-pre:text-zinc-100 dark:prose-pre:bg-zinc-950">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components} urlTransform={urlTransform}>
        {withMinuteLinks(text)}
      </ReactMarkdown>
    </div>
  );
});
