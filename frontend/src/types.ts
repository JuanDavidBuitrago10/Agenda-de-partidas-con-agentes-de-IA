// Mirrors of the API's Pydantic models (src/qa_stories/api/app.py and
// persistence/repositories.py). Times are "hh:mm:ss" strings; dates are ISO strings.

export type Time = string;

export interface StorySummary {
  id: string;
  title: string;
  meetings: string[];
  in_review: boolean;
}

export interface Segment {
  start: Time;
  end: Time;
}

export interface StoryTestCase {
  description: string;
  minute: Time;
}

export interface StoryRecord {
  story_id: string;
  title: string;
  segments: Segment[];
  summary: string;
  expected_behavior: string[];
  test_cases: StoryTestCase[];
  edge_cases: string[];
  open_questions: string[];
  key_screenshots: string[];
  id_confidence: number;
  confidence_reason: string;
}

export interface MeetingRecord {
  meeting_id: string;
  meeting_date: string;
  needs_review: boolean;
  record: StoryRecord;
}

export interface Screenshot {
  meeting_id: string;
  meeting_date: string;
  t: Time | null;
  frame: string;
  description: string | null;
}

export interface StoryDetail {
  id: string;
  title: string;
  records: MeetingRecord[]; // oldest meeting first
  screenshots: Screenshot[];
}

export interface MeetingSummary {
  id: string;
  meeting_date: string;
  participants: string[];
  processed_at: string | null;
  stories: string[];
  has_video: boolean;
}

export interface ToolUse {
  name: string;
  arguments: Record<string, unknown>;
  results?: number | null;
  error?: string | null;
}

export interface ConversationMessage {
  role: "user" | "assistant";
  text: string;
  tools: ToolUse[];
  at?: string;
}

export interface Conversation {
  id: string;
  created_at: string;
  messages: ConversationMessage[];
}

export interface ConversationSummary {
  id: string;
  created_at: string;
  updated_at: string;
  title: string;
  messages: number;
}

/** Events of the POST /chat stream (Server-Sent Events). */
export type ChatEvent =
  | { name: "conversation"; data: { id: string } }
  | { name: "text"; data: { text: string } }
  | { name: "tool"; data: ToolUse }
  | { name: "end"; data: { text: string; tools: ToolUse[] } }
  | { name: "error"; data: { message: string } };
