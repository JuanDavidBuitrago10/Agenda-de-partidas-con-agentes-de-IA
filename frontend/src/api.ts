// Every piece of data comes from the API; the web is presentation only.
import type {
  ChatEvent,
  Conversation,
  ConversationSummary,
  MeetingSummary,
  StoryDetail,
  StorySummary,
} from "./types";

async function errorMessage(response: Response): Promise<string> {
  const body = (await response.json().catch(() => ({}))) as { detail?: unknown };
  return typeof body.detail === "string" ? body.detail : `Error ${response.status}`;
}

async function get<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(await errorMessage(response));
  return (await response.json()) as T;
}

export const api = {
  stories: () => get<StorySummary[]>("/stories"),
  story: (id: string) => get<StoryDetail>(`/stories/${encodeURIComponent(id)}`),
  meetings: () => get<MeetingSummary[]>("/meetings"),
  conversations: () => get<ConversationSummary[]>("/conversations"),
  conversation: (id: string) => get<Conversation>(`/conversations/${encodeURIComponent(id)}`),
  deleteConversation: async (id: string): Promise<void> => {
    const response = await fetch(`/conversations/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (!response.ok) throw new Error(await errorMessage(response));
  },
};

export function videoUrl(meetingId: string, seconds: number): string {
  return `/meetings/${encodeURIComponent(meetingId)}/video#t=${seconds}`;
}

/**
 * Asks the QA agent. The answer arrives as SSE ("event: x\ndata: {...}\n\n") over a
 * POST, which EventSource cannot send, so the stream is read from fetch.
 */
export async function* chat(
  message: string,
  conversationId: string | null,
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const response = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, conversation_id: conversationId }),
    signal,
  });
  if (!response.ok || !response.body) throw new Error(await errorMessage(response));

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });
    let end: number;
    while ((end = pending.indexOf("\n\n")) >= 0) {
      const block = pending.slice(0, end);
      pending = pending.slice(end + 2);
      const name = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (name && data) yield { name, data: JSON.parse(data) } as ChatEvent;
    }
  }
}
