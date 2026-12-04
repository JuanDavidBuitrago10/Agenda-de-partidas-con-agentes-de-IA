/** "00:09:05" -> 545 */
export function toSeconds(time: string): number {
  return time.split(":").map(Number).reduce((total, part) => total * 60 + part, 0);
}

/** "00:09:05" -> "09:05" (hours only when needed). */
export function shortTime(time: string): string {
  return time.startsWith("00:") ? time.slice(3) : time;
}

/** "13:05" -> "00:13:05"; full times stay as they are. */
export function fullTime(time: string): string {
  return time.split(":").length === 2 ? `00:${time.padStart(5, "0")}` : time;
}

export function formatDate(iso: string): string {
  return new Date(iso).toLocaleString("es", { dateStyle: "medium", timeStyle: "short" });
}

export function plural(count: number, singular: string, pluralForm = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : pluralForm}`;
}
