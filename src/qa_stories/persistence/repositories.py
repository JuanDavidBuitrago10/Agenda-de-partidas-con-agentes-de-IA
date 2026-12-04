"""Repositorios: guardar una reunión procesada y buscar fragmentos (RF-09).

Dos partes:

1. ``armar_fragmentos`` es **pura**: decide qué textos se indexan para la
   búsqueda semántica. Se prueba sin base de datos.
2. ``guardar_reunion``, ``guardar_eventos`` y ``buscar`` hablan con Postgres.

Reprocesar una reunión **reemplaza** sus registros, eventos y fragmentos en una
sola transacción (RF-09): primero se borra lo anterior de esa reunión y luego se
inserta lo nuevo. Si algo falla a la mitad, no queda nada a medias.

Qué es un fragmento
-------------------
- ``voz``: una frase, asignada a la historia en cuyo segmento cae.
- ``pantalla``: la descripción de una pantalla, asignada igual.
- ``registro``: piezas del registro de cada historia (resumen, cada
  comportamiento, caso de prueba, caso borde y pregunta abierta), y cada tramo
  sin asignar con su motivo (``historia_id`` nulo). Se parten en piezas cortas
  porque el modelo de embeddings recorta textos largos (unos 128 tokens).
"""

import uuid
from datetime import date, datetime, timedelta
from typing import Any, Literal

import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from qa_stories.domain.models import (
    ScreenEvent,
    StoryRecord,
    Time,
    Timeline,
    UnassignedSpan,
    VoiceEvent,
    seconds_to_time,
    time_to_seconds,
)
from qa_stories.domain.validation import ValidatedRecord

DbConnection = psycopg.Connection[tuple[Any, ...]]
ChunkType = Literal["voice", "screen", "record"]


class MeetingRow(BaseModel):
    """Fila de la tabla ``reuniones``."""

    id: str
    meeting_date: date
    participants: list[str]
    video_path: str | None = None
    transcript_path: str | None = None


class Chunk(BaseModel):
    type: ChunkType
    story_id: str | None
    start_minute: Time | None
    end_minute: Time | None
    text: str


MatchSource = Literal["semantic", "exact"]


class ChunkMatch(Chunk):
    meeting_id: str
    meeting_date: date
    distance: float  # coseno: 0 = idéntico, 2 = opuesto
    # Which list found it: by meaning (embeddings), by exact words, or both.
    matched_by: list[MatchSource] = []


class SaveSummary(BaseModel):
    meeting_id: str
    records: int
    in_review: int
    events: int
    chunks: int


# --- Fragmentos (puro) ----------------------------------------------------------------


def _story_at(t: str, segments: list[tuple[int, int, str]]) -> str | None:
    """Historia cuyo segmento ``[inicio, fin)`` contiene ``t``.

    Si dos segmentos se solapan gana el que empezó más tarde: es el tema al que
    la conversación acaba de pasar.
    """
    second = time_to_seconds(t)
    candidates = [(start, sid) for start, end, sid in segments if start <= second < end]
    return max(candidates)[1] if candidates else None


def build_chunks(
    timeline: Timeline,
    records: list[ValidatedRecord],
    unassigned: list[UnassignedSpan],
) -> list[Chunk]:
    segments = [
        (time_to_seconds(s.start), time_to_seconds(s.end), v.record.story_id)
        for v in records
        for s in v.record.segments
    ]
    chunks: list[Chunk] = []

    voices = [e for e in timeline.events if isinstance(e, VoiceEvent)]
    screens = [e for e in timeline.events if isinstance(e, ScreenEvent)]
    for i, voice in enumerate(voices):
        chunks.append(
            Chunk(
                type="voice",
                story_id=_story_at(voice.t, segments),
                start_minute=voice.t,
                end_minute=voices[i + 1].t if i + 1 < len(voices) else voice.t,
                text=f"{voice.speaker}: {voice.text}",
            )
        )
    for i, screen in enumerate(screens):
        chunks.append(
            Chunk(
                type="screen",
                story_id=_story_at(screen.t, segments),
                start_minute=screen.t,
                end_minute=screens[i + 1].t if i + 1 < len(screens) else None,
                text=f"Pantalla: {screen.description}",
            )
        )

    for validated in records:
        chunks += _record_chunks(validated.record)

    for span in unassigned:
        chunks.append(
            Chunk(
                type="record",
                story_id=None,
                start_minute=span.start,
                end_minute=span.end,
                text=(
                    f"Tramo sin asignar a ninguna historia ({span.start} a {span.end}), "
                    f"pendiente de revisar: {span.reason}"
                ),
            )
        )
    return chunks


def _record_chunks(r: StoryRecord) -> list[Chunk]:
    """Parte un registro en piezas cortas, cada una con el ID y el título de la historia."""
    start = min(r.segments, key=lambda s: time_to_seconds(s.start)).start
    end = max(r.segments, key=lambda s: time_to_seconds(s.end)).end

    def piece(text: str, from_t: str = start, to_t: str = end) -> Chunk:
        return Chunk(
            type="record",
            story_id=r.story_id,
            start_minute=from_t,
            end_minute=to_t,
            text=f"{r.story_id} {r.title}. {text}",
        )

    chunks = [piece(f"Resumen: {r.summary}")]
    chunks += [piece(f"Comportamiento esperado: {c}") for c in r.expected_behavior]
    chunks += [piece(f"Caso de prueba: {c.description}", c.minute, c.minute) for c in r.test_cases]
    chunks += [piece(f"Caso borde: {c}") for c in r.edge_cases]
    chunks += [piece(f"Pregunta abierta: {p}") for p in r.open_questions]
    return chunks


# --- Postgres ----------------------------------------------------------------------------


def _interval(t: str | None) -> timedelta | None:
    return None if t is None else timedelta(seconds=time_to_seconds(t))


def _to_time(interval: timedelta | None) -> str | None:
    return None if interval is None else seconds_to_time(int(interval.total_seconds()))


def _upsert_meeting(connection: DbConnection, meeting: MeetingRow) -> None:
    connection.execute(
        """
        INSERT INTO meetings (id, meeting_date, participants, video_path, transcript_path,
                              processed_at)
        VALUES (%s, %s, %s, %s, %s, now())
        ON CONFLICT (id) DO UPDATE SET
            meeting_date = EXCLUDED.meeting_date,
            participants = EXCLUDED.participants,
            video_path = EXCLUDED.video_path,
            transcript_path = EXCLUDED.transcript_path,
            processed_at = EXCLUDED.processed_at
        """,
        (
            meeting.id,
            meeting.meeting_date,
            meeting.participants,
            meeting.video_path,
            meeting.transcript_path,
        ),
    )


def _replace_events(connection: DbConnection, meeting_id: str, timeline: Timeline) -> None:
    connection.execute("DELETE FROM events WHERE meeting_id = %s", (meeting_id,))
    with connection.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO events (meeting_id, t, type, data) VALUES (%s, %s, %s, %s)",
            [
                (meeting_id, _interval(e.t), e.type, Jsonb(e.model_dump(mode="json")))
                for e in timeline.events
            ],
        )


def save_events(connection: DbConnection, meeting: MeetingRow, timeline: Timeline) -> None:
    """RF-06: guarda la línea de tiempo en ``eventos`` antes de llamar al agente."""
    with connection.transaction():
        _upsert_meeting(connection, meeting)
        _replace_events(connection, meeting.id, timeline)


def save_meeting(
    connection: DbConnection,
    meeting: MeetingRow,
    timeline: Timeline,
    records: list[ValidatedRecord],
    chunks: list[Chunk],
    vectors: list[list[float]],
    embedding_model: str,
) -> SaveSummary:
    """Reemplaza todo lo de una reunión en **una sola transacción** (RF-09)."""
    if len(vectors) != len(chunks):
        raise ValueError("Debe haber un vector por fragmento")

    with connection.transaction():
        _upsert_meeting(connection, meeting)
        connection.execute("DELETE FROM story_records WHERE meeting_id = %s", (meeting.id,))
        connection.execute("DELETE FROM chunks WHERE meeting_id = %s", (meeting.id,))
        _replace_events(connection, meeting.id, timeline)

        with connection.cursor() as cursor:
            # La historia es una entidad que vive entre reuniones: se crea la primera
            # vez y su título se actualiza con el de la reunión más reciente procesada.
            cursor.executemany(
                """
                INSERT INTO stories (id, title) VALUES (%s, %s)
                ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title
                """,
                [(v.record.story_id, v.record.title) for v in records],
            )
            cursor.executemany(
                """
                INSERT INTO story_records (story_id, meeting_id, data, needs_review)
                VALUES (%s, %s, %s, %s)
                """,
                [
                    (
                        v.record.story_id,
                        meeting.id,
                        Jsonb(v.record.model_dump(mode="json")),
                        v.needs_review,
                    )
                    for v in records
                ],
            )
            cursor.executemany(
                """
                INSERT INTO chunks (id, meeting_id, story_id, type, start_minute,
                                        end_minute, text, embedding, embedding_model)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)
                """,
                [
                    (
                        uuid.uuid4(),
                        meeting.id,
                        f.story_id,
                        f.type,
                        _interval(f.start_minute),
                        _interval(f.end_minute),
                        f.text,
                        str(vector),
                        embedding_model,
                    )
                    for f, vector in zip(chunks, vectors, strict=True)
                ],
            )

    return SaveSummary(
        meeting_id=meeting.id,
        records=len(records),
        in_review=sum(1 for v in records if v.needs_review),
        events=len(timeline.events),
        chunks=len(chunks),
    )


# Reciprocal rank fusion: each list adds 1 / (RRF_K + rank). It needs no common
# scale between cosine distance and text rank, and k = 60 is the usual value.
RRF_K = 60
# Candidates taken from each list before fusing.
MIN_POOL = 20


def search(
    connection: DbConnection,
    vector: list[float],
    embedding_model: str,
    limit: int = 8,
    story_id: str | None = None,
    meeting_id: str | None = None,
    fragment_type: ChunkType | None = None,
    text: str | None = None,
) -> list[ChunkMatch]:
    """Hybrid search: by meaning (cosine) and, with ``text``, by exact words.

    The exact list matches the words of ``text`` in the chunk (full text, all
    words; quotes and ``OR`` work as in a web search) or, for identifiers and OCR
    typos, by trigram similarity of ``text`` to some stretch of the chunk. Both
    lists are fused by rank, so a chunk found by both comes first.

    Only chunks of the same ``embedding_model`` are compared by meaning: vectors
    from different models are not comparable.
    """
    conditions = ["f.embedding_model = %(model)s"]
    params: dict[str, Any] = {
        "vector": str(vector),
        "model": embedding_model,
        "limit": limit,
        "pool": max(limit * 4, MIN_POOL),
        "k": RRF_K,
        "text": text or "",
    }
    if story_id is not None:
        conditions.append("f.story_id = %(story_id)s")
        params["story_id"] = story_id
    if meeting_id is not None:
        conditions.append("f.meeting_id = %(meeting_id)s")
        params["meeting_id"] = meeting_id
    if fragment_type is not None:
        conditions.append("f.type = %(type)s")
        params["type"] = fragment_type
    where = " AND ".join(conditions)
    exact = (
        f"""
        SELECT f.id, 'exact' AS source,
               row_number() OVER (ORDER BY greatest(
                   ts_rank_cd(f.text_search, q), word_similarity(%(text)s, f.text)) DESC) AS rank
        FROM chunks f, websearch_to_tsquery('simple', %(text)s) q
        WHERE {where} AND (f.text_search @@ q OR %(text)s <%% f.text)
        ORDER BY rank
        LIMIT %(pool)s
        """
        if text and text.strip()
        else "SELECT NULL::uuid, NULL::text, NULL::bigint WHERE false"
    )
    query = f"""
        WITH semantic AS (
            SELECT f.id, 'semantic' AS source,
                   row_number() OVER (ORDER BY f.embedding <=> %(vector)s::vector) AS rank
            FROM chunks f
            WHERE {where}
            ORDER BY f.embedding <=> %(vector)s::vector
            LIMIT %(pool)s
        ),
        exact AS ({exact}),
        fused AS (
            SELECT id, sum(1.0 / (%(k)s + rank)) AS score,
                   array_agg(source ORDER BY source DESC) AS sources
            FROM (SELECT * FROM semantic UNION ALL SELECT * FROM exact) AS candidates
            GROUP BY id
        )
        SELECT f.type, f.story_id, f.start_minute, f.end_minute, f.text,
               f.meeting_id, r.meeting_date, f.embedding <=> %(vector)s::vector, fused.sources
        FROM fused
        JOIN chunks f ON f.id = fused.id
        JOIN meetings r ON r.id = f.meeting_id
        ORDER BY fused.score DESC, f.embedding <=> %(vector)s::vector
        LIMIT %(limit)s
    """  # the conditions are fixed text; every value goes as a parameter
    rows = connection.execute(query, params).fetchall()
    return [
        ChunkMatch(
            type=row[0],
            story_id=row[1],
            start_minute=_to_time(row[2]),
            end_minute=_to_time(row[3]),
            text=row[4],
            meeting_id=row[5],
            meeting_date=row[6],
            distance=float(row[7]),
            matched_by=list(row[8]),
        )
        for row in rows
    ]


class MomentEvent(BaseModel):
    """One event of the timeline, as the "see the moment" tool shows it."""

    t: Time
    type: Literal["voice", "screen"]
    speaker: str | None = None
    text: str | None = None
    description: str | None = None
    frame: str | None = None


def get_moment(
    connection: DbConnection, meeting_id: str, from_s: int, to_s: int
) -> list[MomentEvent]:
    """What was said and shown in ``[from_s, to_s]`` seconds of a meeting, in order.

    The screen that was already showing when the stretch starts is included too:
    a slide shown at 14:30 is still on screen at 14:48.
    """
    rows = connection.execute(
        """
        (SELECT t, type, data FROM events
         WHERE meeting_id = %(meeting)s AND type = 'screen' AND t < %(from)s
         ORDER BY t DESC LIMIT 1)
        UNION ALL
        (SELECT t, type, data FROM events
         WHERE meeting_id = %(meeting)s AND t BETWEEN %(from)s AND %(to)s)
        ORDER BY t
        """,
        {
            "meeting": meeting_id,
            "from": timedelta(seconds=max(0, from_s)),
            "to": timedelta(seconds=max(0, to_s)),
        },
    ).fetchall()
    return [
        MomentEvent(
            t=seconds_to_time(int(row[0].total_seconds())),
            type=row[1],
            speaker=row[2].get("speaker"),
            text=row[2].get("text"),
            description=row[2].get("description"),
            frame=row[2].get("frame"),
        )
        for row in rows
    ]


def screen_at(connection: DbConnection, meeting_id: str, second: int) -> MomentEvent | None:
    """The screen that was showing at ``second``: the last one shown at or before it."""
    row = connection.execute(
        """
        SELECT t, type, data FROM events
        WHERE meeting_id = %s AND type = 'screen' AND t <= %s
        ORDER BY t DESC LIMIT 1
        """,
        (meeting_id, timedelta(seconds=max(0, second))),
    ).fetchone()
    if row is None:
        return None
    return MomentEvent(
        t=seconds_to_time(int(row[0].total_seconds())),
        type=row[1],
        description=row[2].get("description"),
        frame=row[2].get("frame"),
    )


# --- Lecturas para el agente de QA y la API (fase 5) --------------------------------------
# Todas son SELECT. El agente las usa a través de herramientas_qa.py, que además
# las corre dentro de una transacción READ ONLY.


class StorySummary(BaseModel):
    id: str
    title: str
    meetings: list[str]
    in_review: bool  # alguno de sus registros está marcado para revisión


class MeetingRecord(BaseModel):
    meeting_id: str
    meeting_date: date
    needs_review: bool
    record: StoryRecord


class Screenshot(BaseModel):
    meeting_id: str
    meeting_date: date
    t: Time | None
    frame: str
    description: str | None


class MeetingSummary(BaseModel):
    id: str
    meeting_date: date
    participants: list[str]
    processed_at: datetime | None
    stories: list[str]
    has_video: bool


def list_stories(connection: DbConnection) -> list[StorySummary]:
    rows = connection.execute(
        """
        SELECT h.id, h.title,
               array_agg(r.meeting_id ORDER BY m.meeting_date, r.meeting_id),
               bool_or(r.needs_review)
        FROM stories h
        JOIN story_records r ON r.story_id = h.id
        JOIN meetings m ON m.id = r.meeting_id
        GROUP BY h.id, h.title
        ORDER BY (substring(h.id FROM 4))::int
        """
    ).fetchall()
    return [StorySummary(id=f[0], title=f[1], meetings=f[2], in_review=f[3]) for f in rows]


def get_records(connection: DbConnection, story_id: str) -> list[MeetingRecord]:
    """Historial de una historia: un registro por reunión, de la más antigua a la más reciente."""
    rows = connection.execute(
        """
        SELECT r.meeting_id, m.meeting_date, r.needs_review, r.data
        FROM story_records r JOIN meetings m ON m.id = r.meeting_id
        WHERE r.story_id = %s
        ORDER BY m.meeting_date, r.meeting_id
        """,
        (story_id,),
    ).fetchall()
    return [
        MeetingRecord(
            meeting_id=f[0],
            meeting_date=f[1],
            needs_review=f[2],
            record=StoryRecord.model_validate(f[3]),
        )
        for f in rows
    ]


def get_screenshots(connection: DbConnection, story_id: str) -> list[Screenshot]:
    """Capturas clave de una historia, con su minuto y descripción tomados de ``eventos``."""
    rows = connection.execute(
        """
        SELECT r.meeting_id, m.meeting_date, screenshot.frame, e.t, e.data ->> 'description'
        FROM story_records r
        JOIN meetings m ON m.id = r.meeting_id
        CROSS JOIN LATERAL
            jsonb_array_elements_text(r.data -> 'key_screenshots') AS screenshot(frame)
        LEFT JOIN events e
               ON e.meeting_id = r.meeting_id AND e.type = 'screen'
              AND e.data ->> 'frame' = screenshot.frame
        WHERE r.story_id = %s
        ORDER BY m.meeting_date, r.meeting_id, e.t
        """,
        (story_id,),
    ).fetchall()
    return [
        Screenshot(
            meeting_id=f[0], meeting_date=f[1], frame=f[2], t=_to_time(f[3]), description=f[4]
        )
        for f in rows
    ]


def list_meetings(connection: DbConnection) -> list[MeetingSummary]:
    rows = connection.execute(
        """
        SELECT m.id, m.meeting_date, m.participants, m.processed_at,
               coalesce(array_agg(r.story_id ORDER BY r.story_id)
                        FILTER (WHERE r.story_id IS NOT NULL), '{}'),
               m.video_path IS NOT NULL
        FROM meetings m LEFT JOIN story_records r ON r.meeting_id = m.id
        GROUP BY m.id
        ORDER BY m.meeting_date DESC, m.id
        """
    ).fetchall()
    return [
        MeetingSummary(
            id=f[0],
            meeting_date=f[1],
            participants=f[2],
            processed_at=f[3],
            stories=f[4],
            has_video=f[5],
        )
        for f in rows
    ]


class EnvironmentMarks(BaseModel):
    """Lo que el pipeline dejó en la base y que el agente de QA lee para orientarse.

    Es la coordinación por estigmergia: el estructurador y el agente de QA no se
    hablan; el primero deja marcas (registros, revisiones, tramos sin historia,
    fragmentos con su modelo de embeddings) y el segundo las percibe.
    """

    meetings: list[MeetingSummary]
    stories: list[StorySummary]
    unassigned_spans: int
    embedding_models: list[str]


def environment_marks(connection: DbConnection) -> EnvironmentMarks:
    row = connection.execute(
        """
        SELECT count(*) FILTER (WHERE story_id IS NULL),
               coalesce(array_agg(DISTINCT embedding_model), '{}')
        FROM chunks
        """
    ).fetchone()
    unassigned_count, model_names = (0, []) if row is None else (row[0], row[1])
    return EnvironmentMarks(
        meetings=list_meetings(connection),
        stories=list_stories(connection),
        unassigned_spans=unassigned_count,
        embedding_models=[m for m in model_names if m],
    )


def video_path(connection: DbConnection, meeting_id: str) -> str | None:
    row = connection.execute(
        "SELECT video_path FROM meetings WHERE id = %s", (meeting_id,)
    ).fetchone()
    return None if row is None else row[0]


# --- Conversaciones de QA (las escribe la API, nunca el agente) ------------------------------


class ToolUse(BaseModel):
    """Registro de una llamada a herramienta, guardado junto a la respuesta (RF-10)."""

    name: str
    arguments: dict[str, Any]
    results: int | None = None  # cuántos elementos devolvió
    error: str | None = None


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str
    tools: list[ToolUse] = []
    at: datetime


class Conversation(BaseModel):
    id: uuid.UUID
    created_at: datetime
    messages: list[ConversationMessage]


class ConversationSummary(BaseModel):
    """Una conversación en la lista para retomarla. ``titulo`` es su primera pregunta."""

    id: uuid.UUID
    created_at: datetime
    updated_at: datetime
    title: str
    messages: int


def list_conversations(connection: DbConnection, limit: int = 50) -> list[ConversationSummary]:
    """Las conversaciones con mensajes, de la más reciente a la más antigua.

    Las vacías (creadas pero sin respuesta guardada) no se listan: no hay nada
    que retomar.
    """
    rows = connection.execute(
        """
        SELECT id, created_at,
               coalesce((messages -> -1 ->> 'at')::timestamptz, created_at) AS updated_at,
               messages -> 0 ->> 'text',
               jsonb_array_length(messages)
        FROM qa_conversations
        WHERE jsonb_array_length(messages) > 0
        ORDER BY updated_at DESC, id
        LIMIT %s
        """,
        (limit,),
    ).fetchall()
    return [
        ConversationSummary(
            id=f[0], created_at=f[1], updated_at=f[2], title=f[3] or "", messages=f[4]
        )
        for f in rows
    ]


def create_conversation(connection: DbConnection) -> uuid.UUID:
    conversation_id = uuid.uuid4()
    with connection.transaction():
        connection.execute(
            "INSERT INTO qa_conversations (id, messages) VALUES (%s, '[]'::jsonb)",
            (conversation_id,),
        )
    return conversation_id


def get_conversation(connection: DbConnection, conversation_id: uuid.UUID) -> Conversation | None:
    row = connection.execute(
        "SELECT id, created_at, messages FROM qa_conversations WHERE id = %s", (conversation_id,)
    ).fetchone()
    if row is None:
        return None
    return Conversation(id=row[0], created_at=row[1], messages=row[2])


def delete_conversation(connection: DbConnection, conversation_id: uuid.UUID) -> bool:
    """Deletes a conversation and its messages. ``False`` if it did not exist."""
    with connection.transaction():
        cursor = connection.execute(
            "DELETE FROM qa_conversations WHERE id = %s", (conversation_id,)
        )
    return cursor.rowcount > 0


def add_messages(
    connection: DbConnection, conversation_id: uuid.UUID, messages: list[ConversationMessage]
) -> None:
    new_messages = [m.model_dump(mode="json") for m in messages]
    with connection.transaction():
        cursor = connection.execute(
            "UPDATE qa_conversations SET messages = messages || %s WHERE id = %s",
            (Jsonb(new_messages), conversation_id),
        )
        if cursor.rowcount != 1:
            raise LookupError(f"No existe la conversación {conversation_id}")
