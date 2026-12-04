import { Tooltip } from "radix-ui";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "./api";
import { ChatInput } from "./components/ChatInput";
import { ChatView } from "./components/ChatView";
import { ConversationSidebar } from "./components/ConversationSidebar";
import { StoriesPanel } from "./components/StoriesPanel";
import { TopNav } from "./components/TopNav";
import { SidePanel } from "./components/ui/SidePanel";
import { useAsync } from "./hooks/useAsync";
import { useChat } from "./hooks/useChat";
import { useOpenStory } from "./hooks/useHashRoute";
import { useMediaQuery } from "./hooks/useMediaQuery";
import { useTheme } from "./hooks/useTheme";
import { MeetingsContext } from "./lib/meetings";
import { plural } from "./lib/time";

// Below this width the side panels start closed and open over the chat.
const WIDE = "(min-width: 1024px)";

/**
 * QA web (RF-12): conversations on the left, chat in the center, user stories on the
 * right. Presentation only: every piece of data comes from the API.
 */
export function App() {
  const { theme, toggle } = useTheme();
  const isWide = useMediaQuery(WIDE);
  const [showConversations, setShowConversations] = useState(isWide);
  const [showStories, setShowStories] = useState(isWide);

  // Going from wide to narrow closes both panels so the chat keeps the screen;
  // going back to wide shows them again.
  useEffect(() => {
    setShowConversations(isWide);
    setShowStories(isWide);
  }, [isWide]);
  const storyId = useOpenStory();

  const meetings = useAsync(api.meetings, []);
  const meetingList = meetings.status === "ready" ? meetings.data : null;
  const meetingMap = useMemo(() => new Map((meetingList ?? []).map((m) => [m.id, m])), [meetingList]);
  const meetingsSummary =
    meetings.status === "ready"
      ? `${plural(meetings.data.length, "reunión", "reuniones")} procesada${meetings.data.length === 1 ? "" : "s"}`
      : "";

  const conversations = useAsync(api.conversations, []);
  const reloadConversations = conversations.reload;
  const onSaved = useCallback(() => reloadConversations(), [reloadConversations]);
  const chat = useChat(onSaved);

  // On a narrow screen the conversations panel covers the chat: choosing one closes it.
  const openConversation = useCallback(
    (id: string | null) => {
      chat.open(id);
      if (!isWide) setShowConversations(false);
    },
    [chat.open, isWide],
  );

  // Deleting the open conversation also clears the chat, so the next question starts a new one.
  const deleteConversation = useCallback(
    (id: string) => {
      api.deleteConversation(id).then(
        () => {
          if (id === chat.conversationId) chat.open(null);
          reloadConversations();
        },
        (error: unknown) =>
          window.alert(`No se pudo borrar la conversación: ${error instanceof Error ? error.message : error}`),
      );
    },
    [chat.open, chat.conversationId, reloadConversations],
  );

  // Opening a story from the address bar shows the panel if it was closed. Not on a
  // narrow screen: a reload there must not cover the chat by itself.
  useEffect(() => {
    if (storyId && isWide) setShowStories(true);
  }, [storyId, isWide]);

  return (
    <MeetingsContext value={meetingMap}>
      <Tooltip.Provider delayDuration={200}>
        <div className="flex h-full flex-col">
          <TopNav
            theme={theme}
            onToggleTheme={toggle}
            meetingsSummary={meetingsSummary}
            showConversations={showConversations}
            showStories={showStories}
            onToggleConversations={() => {
              setShowConversations((v) => !v);
              if (!isWide) setShowStories(false);
            }}
            onToggleStories={() => {
              setShowStories((v) => !v);
              if (!isWide) setShowConversations(false);
            }}
          />
          <div className="flex min-h-0 flex-1">
            <SidePanel
              side="left"
              title="Conversaciones"
              open={showConversations}
              overlay={!isWide}
              onClose={() => setShowConversations(false)}
            >
              <ConversationSidebar
                conversations={conversations}
                currentId={chat.conversationId}
                disabled={chat.busy}
                onOpen={openConversation}
                onDelete={deleteConversation}
              />
            </SidePanel>
            <main className="flex min-w-0 flex-1 flex-col" aria-label="Chat de QA">
              <ChatView messages={chat.messages} />
              <ChatInput busy={chat.busy} onSend={chat.send} />
            </main>
            <SidePanel
              side="right"
              title="Historias de usuario"
              open={showStories}
              overlay={!isWide}
              onClose={() => setShowStories(false)}
            >
              <StoriesPanel storyId={storyId} />
            </SidePanel>
          </div>
        </div>
      </Tooltip.Provider>
    </MeetingsContext>
  );
}
