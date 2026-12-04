import { useCallback, useEffect, useRef, useState } from "react";
import { api, chat } from "../api";
import type { ConversationMessage, ToolUse } from "../types";

const CONVERSATION_KEY = "qa-stories:conversation";

export interface ChatMessage extends ConversationMessage {
  pending?: boolean; // the answer is still arriving
  failed?: boolean;
}

/**
 * The open conversation. Its messages live on the server (qa_conversations); the
 * browser only remembers the open one's ID. They are the context (short-term memory)
 * the API hands the agent on every question.
 */
export function useChat(onSaved: () => void) {
  const [conversationId, setConversationId] = useState<string | null>(() =>
    localStorage.getItem(CONVERSATION_KEY),
  );
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [busy, setBusy] = useState(false);
  const loadedId = useRef<string | null>(null);

  const remember = (id: string | null) => {
    if (id) localStorage.setItem(CONVERSATION_KEY, id);
    else localStorage.removeItem(CONVERSATION_KEY);
    setConversationId(id);
  };

  // Loads a conversation when it is chosen (or on start), not when /chat creates one:
  // in that case the messages are already on screen.
  useEffect(() => {
    if (!conversationId || conversationId === loadedId.current) return;
    let current = true;
    api.conversation(conversationId).then(
      (conversation) => {
        if (!current) return;
        loadedId.current = conversationId;
        setMessages(conversation.messages);
      },
      () => {
        if (!current) return;
        remember(null); // it no longer exists on the server
        setMessages([]);
      },
    );
    return () => {
      current = false;
    };
  }, [conversationId]);

  const open = useCallback(
    (id: string | null) => {
      // While an answer is arriving the conversation does not change: they would mix.
      if (busy) return;
      loadedId.current = null;
      if (!id) setMessages([]);
      remember(id);
    },
    [busy],
  );

  const send = useCallback(
    async (question: string) => {
      if (busy) return;
      setBusy(true);
      const updateAnswer = (change: Partial<ChatMessage>) =>
        setMessages((list) => [...list.slice(0, -1), { ...list[list.length - 1]!, ...change }]);
      setMessages((list) => [
        ...list,
        { role: "user", text: question, tools: [] },
        { role: "assistant", text: "", tools: [], pending: true },
      ]);

      let text = "";
      const tools: ToolUse[] = [];
      try {
        for await (const event of chat(question, conversationId)) {
          switch (event.name) {
            case "conversation":
              loadedId.current = event.data.id;
              remember(event.data.id);
              break;
            case "text":
              text += event.data.text;
              break;
            case "tool":
              tools.push(event.data);
              break;
            case "end":
              text = event.data.text;
              break;
            case "error":
              throw new Error(event.data.message);
          }
          updateAnswer({ text, tools: [...tools] });
        }
        updateAnswer({ pending: false });
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        updateAnswer({ text: `No se pudo responder: ${message}`, pending: false, failed: true });
      } finally {
        setBusy(false);
        onSaved(); // the new or updated conversation moves to the top of the list
      }
    },
    [busy, conversationId, onSaved],
  );

  return { conversationId, messages, busy, send, open };
}
