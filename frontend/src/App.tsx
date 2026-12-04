import { Tooltip } from "radix-ui";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "./api";
import { ChatInput } from "./components/ChatInput";
import { ChatView } from "./components/ChatView";
import { ConversationSidebar } from "./components/ConversationSidebar";
import { StoriesPanel } from "./components/StoriesPanel";
import { TopNav } from "./components/TopNav";
import { useAsync } from "./hooks/useAsync";
import { useChat } from "./hooks/useChat";
import { useOpenStory } from "./hooks/useHashRoute";
import { useTheme } from "./hooks/useTheme";
import { MeetingsContext } from "./lib/meetings";
import { plural } from "./lib/time";

// On narrow screens the side panels start closed so the chat has room.
const wide = () => window.matchMedia("(min-width: 1024px)").matches;

/**
 * QA web (RF-12): conversations on the left, chat in the center, user stories on the
 * right. Presentation only: every piece of data comes from the API.
 */
export function App() {
  const { theme, toggle } = useTheme();
  const [showConversations, setShowConversations] = useState(wide);
  const [showStories, setShowStories] = useState(wide);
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

  // Opening a story (a link or the address bar) shows the panel if it was closed.
  useEffect(() => {
    if (storyId) setShowStories(true);
  }, [storyId]);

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
            onToggleConversations={() => setShowConversations((v) => !v)}
            onToggleStories={() => setShowStories((v) => !v)}
          />
          <div className="flex min-h-0 flex-1">
            {showConversations && (
              <ConversationSidebar
                conversations={conversations}
                currentId={chat.conversationId}
                disabled={chat.busy}
                onOpen={chat.open}
              />
            )}
            <main className="flex min-w-0 flex-1 flex-col" aria-label="Chat de QA">
              <ChatView messages={chat.messages} />
              <ChatInput busy={chat.busy} onSend={chat.send} />
            </main>
            {showStories && <StoriesPanel storyId={storyId} />}
          </div>
        </div>
      </Tooltip.Provider>
    </MeetingsContext>
  );
}
