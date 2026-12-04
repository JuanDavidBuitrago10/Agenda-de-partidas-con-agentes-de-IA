import { createContext, useContext } from "react";
import type { MeetingSummary } from "../types";

/** Processed meetings by ID, to know whether a minute can link to a video. */
export const MeetingsContext = createContext<ReadonlyMap<string, MeetingSummary>>(new Map());

export const useMeetings = () => useContext(MeetingsContext);
