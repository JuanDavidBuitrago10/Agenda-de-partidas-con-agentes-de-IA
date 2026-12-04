// The agent cites "(reunión sim-2611, min 13:05)" or "(reunión X, min 00:56:38–00:57:26)".
// Before rendering the Markdown, each minute becomes a link with the `minuto:` scheme;
// the Markdown `a` component turns those into <MinuteLink> (video at that second).
// Code (fenced blocks and `inline`) is left untouched.

export const MINUTE_SCHEME = "minuto:";

// "(reunión X, min <times>)": every time inside is linked, whatever joins them
// ("13:05", "00:56:38–00:57:26", "00:26:56 y 00:26:57", "12:00, 14:30").
// The ID may come shortened with a leading ellipsis ("…recording"); resolveMeeting
// decides whether it still names one meeting. A bare "(min 24:20)" belongs to the
// meeting cited last before it: the agent drops the ID after naming it once.
const CITATION = /\(reunión ([….]*[\w-]+), min ([^()\n]+)\)|\(min ([^()\n]+)\)/g;
const TIME = /\b\d{1,2}:\d{2}(?::\d{2})?\b/g;
// The agent sometimes writes the ID as code: "(reunión `id`, min 13:05)".
const CODE_ID = /\(reunión `([^`\n]+)`, min /g;

function linkTimes(meetingId: string, times: string): string {
  return times.replace(TIME, (time) => `[${time}](${MINUTE_SCHEME}${encodeURIComponent(meetingId)}/${time})`);
}

export function withMinuteLinks(markdown: string): string {
  let lastMeeting: string | null = null;
  const linkCitations = (text: string) =>
    text.replace(CITATION, (match, meetingId: string | undefined, times: string | undefined, bare: string | undefined) => {
      if (meetingId && times) {
        lastMeeting = meetingId;
        return `(reunión ${meetingId}, min ${linkTimes(meetingId, times)})`;
      }
      return lastMeeting && bare ? `(min ${linkTimes(lastMeeting, bare)})` : match;
    });
  // Fenced blocks keep their text as written; outside them, a code-formatted ID in a
  // citation loses its backticks, and the remaining `spans` are code too.
  return markdown
    .split(/(```[\s\S]*?(?:```|$))/g)
    .map((block, i) =>
      i % 2 === 1
        ? block
        : block
            .replace(CODE_ID, "(reunión $1, min ")
            .split(/(`[^`\n]+`)/g)
            .map((piece, j) => (j % 2 === 1 ? piece : linkCitations(piece)))
            .join(""),
    )
    .join("");
}

/** "minuto:sim-2611/13:05" -> { meetingId: "sim-2611", time: "13:05" } */
export function parseMinuteHref(href: string): { meetingId: string; time: string } | null {
  if (!href.startsWith(MINUTE_SCHEME)) return null;
  const [meetingId, time] = href.slice(MINUTE_SCHEME.length).split("/");
  return meetingId && time ? { meetingId: decodeURIComponent(meetingId), time } : null;
}
