// The agent cites "(reunión sim-2611, min 13:05)" or "(reunión X, min 00:56:38–00:57:26)".
// Before rendering the Markdown, each minute becomes a link with the `minuto:` scheme;
// the Markdown `a` component turns those into <MinuteLink> (video at that second).
// Code (fenced blocks and `inline`) is left untouched.

export const MINUTE_SCHEME = "minuto:";

// "(reunión X, min <times>)": every time inside is linked, whatever joins them
// ("13:05", "00:56:38–00:57:26", "00:26:56 y 00:26:57", "12:00, 14:30").
// The ID may come shortened with a leading ellipsis ("…recording"); resolveMeeting
// decides whether it still names one meeting.
const CITATION = /\(reunión ([….]*[\w-]+), min ([^()\n]+)\)/g;
const TIME = /\b\d{1,2}:\d{2}(?::\d{2})?\b/g;

function linkCitations(text: string): string {
  return text.replace(CITATION, (_match, meetingId: string, times: string) => {
    const linked = times.replace(
      TIME,
      (time) => `[${time}](${MINUTE_SCHEME}${encodeURIComponent(meetingId)}/${time})`,
    );
    return `(reunión ${meetingId}, min ${linked})`;
  });
}

export function withMinuteLinks(markdown: string): string {
  // Odd pieces are code (``` blocks or `spans`), which keep their text as written.
  return markdown
    .split(/(```[\s\S]*?(?:```|$)|`[^`\n]+`)/g)
    .map((piece, i) => (i % 2 === 1 ? piece : linkCitations(piece)))
    .join("");
}

/** "minuto:sim-2611/13:05" -> { meetingId: "sim-2611", time: "13:05" } */
export function parseMinuteHref(href: string): { meetingId: string; time: string } | null {
  if (!href.startsWith(MINUTE_SCHEME)) return null;
  const [meetingId, time] = href.slice(MINUTE_SCHEME.length).split("/");
  return meetingId && time ? { meetingId: decodeURIComponent(meetingId), time } : null;
}
