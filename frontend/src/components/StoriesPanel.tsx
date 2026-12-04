import { ArrowLeft, ChevronRight } from "lucide-react";
import type { ReactNode } from "react";
import { api } from "../api";
import { useAsync } from "../hooks/useAsync";
import { storyHref } from "../hooks/useHashRoute";
import { plural } from "../lib/time";
import type { MeetingRecord, Screenshot } from "../types";
import { MinuteLink } from "./MinuteLink";

const ERROR = "rounded-lg bg-red-50 p-3 text-sm text-red-700 dark:bg-red-950/50 dark:text-red-300";

function ReviewTag() {
  return (
    <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-800 dark:bg-amber-900/40 dark:text-amber-300">
      revisión
    </span>
  );
}

function StoryList() {
  const stories = useAsync(api.stories, []);
  if (stories.status === "loading") return <p className="text-sm text-text-muted">Cargando…</p>;
  if (stories.status === "error") return <p className={ERROR}>No se pudo cargar: {stories.error}</p>;
  if (!stories.data.length) {
    return (
      <p className="text-sm text-text-muted">
        Aún no hay reuniones procesadas. Corre <code>qa run</code>.
      </p>
    );
  }
  return (
    <>
      <p className="mb-3 text-sm text-text-muted">
        Abre una historia para ver su historial por reunión y sus casos de prueba.
      </p>
      <ul className="space-y-1.5">
        {stories.data.map((s) => (
          <li key={s.id}>
            <a
              href={storyHref(s.id)}
              className="group flex items-center gap-2 rounded-lg border border-border px-3 py-2 transition-colors hover:border-primary hover:bg-primary-soft"
            >
              <span className="min-w-0 flex-1">
                <span className="block font-mono text-xs text-primary-text">{s.id}</span>
                <span className="block truncate text-sm text-text">{s.title}</span>
                <span className="mt-1 flex items-center gap-1.5 text-xs text-text-muted">
                  {plural(s.meetings.length, "reunión", "reuniones")}
                  {s.in_review && <ReviewTag />}
                </span>
              </span>
              <ChevronRight className="size-4 shrink-0 text-text-muted group-hover:text-primary-text" aria-hidden />
            </a>
          </li>
        ))}
      </ul>
    </>
  );
}

function Section<T>({ title, items, render }: { title: string; items: T[]; render: (item: T) => ReactNode }) {
  if (!items.length) return null;
  return (
    <div className="mt-3">
      <h4 className="mb-1 text-xs font-semibold tracking-wide text-text-muted uppercase">{title}</h4>
      <ul className="list-disc space-y-1 pl-5 text-sm marker:text-text-muted">
        {items.map((item, i) => (
          <li key={i}>{render(item)}</li>
        ))}
      </ul>
    </div>
  );
}

function MeetingEntry({ entry, screenshots }: { entry: MeetingRecord; screenshots: Screenshot[] }) {
  const { record, meeting_id: meetingId } = entry;
  const own = screenshots.filter((s) => s.meeting_id === meetingId);
  return (
    <article className="rounded-xl border border-border p-3">
      <header>
        <h3 className="text-sm font-semibold">
          Reunión {meetingId} · {entry.meeting_date}
        </h3>
        <p className="mt-1 flex flex-wrap items-center gap-1 text-xs text-text-muted">
          Segmentos:
          {record.segments.map((s, i) => (
            <span key={i} className="inline-flex items-center gap-0.5">
              <MinuteLink meetingId={meetingId} time={s.start} />–
              <MinuteLink meetingId={meetingId} time={s.end} />
            </span>
          ))}
        </p>
      </header>
      {entry.needs_review && (
        <p className="mt-2 rounded-lg bg-amber-50 p-2 text-xs text-amber-800 dark:bg-amber-900/30 dark:text-amber-300">
          Marcado para revisión (confianza {record.id_confidence}): {record.confidence_reason}
        </p>
      )}
      <p className="mt-2 text-sm">{record.summary}</p>
      <Section
        title="Casos de prueba"
        items={record.test_cases}
        render={(c) => (
          <>
            {c.description} <MinuteLink meetingId={meetingId} time={c.minute} />
          </>
        )}
      />
      <Section title="Comportamiento esperado" items={record.expected_behavior} render={(t) => t} />
      <Section title="Casos borde" items={record.edge_cases} render={(t) => t} />
      <Section title="Preguntas abiertas" items={record.open_questions} render={(t) => t} />
      <Section
        title="Capturas clave"
        items={own}
        render={(s) => (
          <>
            {s.description || s.frame} {s.t && <MinuteLink meetingId={meetingId} time={s.t} />}
          </>
        )}
      />
    </article>
  );
}

function StoryDetailView({ id }: { id: string }) {
  const story = useAsync(() => api.story(id), [id]);
  if (story.status === "loading") return <p className="text-sm text-text-muted">Cargando {id}…</p>;
  if (story.status === "error") return <p className={ERROR}>{story.error}</p>;
  const { data } = story;
  return (
    <>
      <h2 className="text-base font-semibold">
        <span className="mr-2 font-mono text-sm text-primary-text">{data.id}</span>
        {data.title}
      </h2>
      <p className="mt-1 mb-3 text-xs text-text-muted">
        Discutida en {plural(data.records.length, "reunión", "reuniones")}; la más reciente primero.
      </p>
      <div className="space-y-3">
        {[...data.records].reverse().map((r) => (
          <MeetingEntry key={r.meeting_id} entry={r} screenshots={data.screenshots} />
        ))}
      </div>
    </>
  );
}

/** The user stories, on the right: the list, or one story's detail (#/historias/<id>). */
export function StoriesPanel({ storyId }: { storyId: string | null }) {
  return (
    <aside
      id="stories"
      aria-label="Historias de usuario"
      className="flex h-full w-96 max-w-[85vw] shrink-0 flex-col border-l border-border bg-surface-muted"
    >
      <div className="flex h-12 shrink-0 items-center gap-2 border-b border-border px-4">
        {storyId ? (
          <a href="#/" className="inline-flex items-center gap-1 text-sm text-primary-text hover:underline">
            <ArrowLeft className="size-4" aria-hidden />
            Todas las historias
          </a>
        ) : (
          <h2 className="text-sm font-semibold">Historias de usuario</h2>
        )}
      </div>
      <div className="flex-1 overflow-y-auto p-4" aria-live="polite">
        {storyId ? <StoryDetailView key={storyId} id={storyId} /> : <StoryList />}
      </div>
    </aside>
  );
}
