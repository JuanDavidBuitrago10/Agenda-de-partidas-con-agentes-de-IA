import { PlayCircle } from "lucide-react";
import { videoUrl } from "../api";
import { resolveMeeting, useMeetings } from "../lib/meetings";
import { fullTime, shortTime, toSeconds } from "../lib/time";
import { Tip } from "./ui/Tip";

const STYLE =
  "inline-flex items-center gap-0.5 rounded bg-primary-soft px-1.5 py-px font-mono text-[0.85em] text-primary-text no-underline";

/** A meeting minute. With a video it opens the MP4 at that second; without one (simulated mode) it is plain text. */
export function MinuteLink({ meetingId, time }: { meetingId: string; time: string }) {
  const meeting = resolveMeeting(useMeetings(), meetingId);
  const label = shortTime(fullTime(time));
  if (meeting?.has_video) {
    return (
      <a
        className={`${STYLE} hover:bg-primary hover:text-white`}
        href={videoUrl(meeting.id, toSeconds(fullTime(time)))}
        target="_blank"
        rel="noopener"
        title={`Ver la reunión ${meeting.id} en ${label}`}
      >
        <PlayCircle className="size-3" aria-hidden />
        {label}
      </a>
    );
  }
  return (
    <Tip label={meeting ? "Esta reunión no tiene video (modo simulado)" : `No se encontró la reunión ${meetingId}`}>
      <span className={`${STYLE} cursor-help opacity-80`} tabIndex={0}>
        {label}
      </span>
    </Tip>
  );
}
