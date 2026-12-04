import { createContext, useContext } from "react";
import type { MeetingSummary } from "../types";

/** Processed meetings by ID, to know whether a minute can link to a video. */
export const MeetingsContext = createContext<ReadonlyMap<string, MeetingSummary>>(new Map());

export const useMeetings = () => useContext(MeetingsContext);

// Shorter tails ("R", "rec") would match meetings by accident.
const MIN_TAIL = 4;

/**
 * The meeting a citation names. The agent is told to copy the ID whole, but long IDs
 * (web-videos recordings) still come back shortened: "…recording", or the story ID
 * instead of the meeting's. Those resolve only when exactly one meeting fits; an
 * ambiguous one stays unresolved rather than linking to the wrong video.
 */
export function resolveMeeting(
  meetings: ReadonlyMap<string, MeetingSummary>,
  cited: string,
): MeetingSummary | undefined {
  const exact = meetings.get(cited);
  if (exact) return exact;
  const tail = cited.replace(/^[….]+/, "");
  if (tail.length < MIN_TAIL) return undefined;
  const all = [...meetings.values()];
  const byTail = all.filter((m) => m.id.endsWith(tail));
  if (byTail.length === 1) return byTail[0];
  if (byTail.length > 1) return undefined;
  const byStory = all.filter((m) => m.stories.includes(tail));
  return byStory.length === 1 ? byStory[0] : undefined;
}
