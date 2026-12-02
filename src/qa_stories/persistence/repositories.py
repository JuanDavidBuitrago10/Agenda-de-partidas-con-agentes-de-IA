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

Conexion = psycopg.Connection[tuple[Any, ...]]
TipoFragmento = Literal["voice", "screen", "record"]


class DatosReunion(BaseModel):
    """Fila de la tabla ``reuniones``."""

    id: str
    meeting_date: date
    participantes: list[str]
    ruta_video: str | None = None
    ruta_transcript: str | None = None


class Fragmento(BaseModel):
    type: TipoFragmento
    story_id: str | None
    minuto_inicio: Time | None
    minuto_fin: Time | None
    text: str


class FragmentoEncontrado(Fragmento):
    meeting_id: str
    meeting_date: date
    distancia: float  # coseno: 0 = idéntico, 2 = opuesto


class ResumenGuardado(BaseModel):
    meeting_id: str
    registros: int
    in_review: int
    events: int
    fragmentos: int


# --- Fragmentos (puro) ----------------------------------------------------------------


def _historia_en(t: str, segments: list[tuple[int, int, str]]) -> str | None:
    """Historia cuyo segmento ``[inicio, fin)`` contiene ``t``.

    Si dos segmentos se solapan gana el que empezó más tarde: es el tema al que
    la conversación acaba de pasar.
    """
    segundo = time_to_seconds(t)
    candidatas = [(start, hid) for start, end, hid in segments if start <= segundo < end]
    return max(candidatas)[1] if candidatas else None


def armar_fragmentos(
    linea: Timeline,
    registros: list[ValidatedRecord],
    unassigned: list[UnassignedSpan],
) -> list[Fragmento]:
    segments = [
        (time_to_seconds(s.start), time_to_seconds(s.end), v.record.story_id)
        for v in registros
        for s in v.record.segments
    ]
    fragmentos: list[Fragmento] = []

    voces = [e for e in linea.events if isinstance(e, VoiceEvent)]
    pantallas = [e for e in linea.events if isinstance(e, ScreenEvent)]
    for i, voz in enumerate(voces):
        fragmentos.append(
            Fragmento(
                type="voice",
                story_id=_historia_en(voz.t, segments),
                minuto_inicio=voz.t,
                minuto_fin=voces[i + 1].t if i + 1 < len(voces) else voz.t,
                text=f"{voz.speaker}: {voz.text}",
            )
        )
    for i, pantalla in enumerate(pantallas):
        fragmentos.append(
            Fragmento(
                type="screen",
                story_id=_historia_en(pantalla.t, segments),
                minuto_inicio=pantalla.t,
                minuto_fin=pantallas[i + 1].t if i + 1 < len(pantallas) else None,
                text=f"Pantalla: {pantalla.description}",
            )
        )

    for validado in registros:
        fragmentos += _fragmentos_de_registro(validado.record)

    for tramo in unassigned:
        fragmentos.append(
            Fragmento(
                type="record",
                story_id=None,
                minuto_inicio=tramo.start,
                minuto_fin=tramo.end,
                text=(
                    f"Tramo sin asignar a ninguna historia ({tramo.start} a {tramo.end}), "
                    f"pendiente de revisar: {tramo.reason}"
                ),
            )
        )
    return fragmentos


def _fragmentos_de_registro(r: StoryRecord) -> list[Fragmento]:
    """Parte un registro en piezas cortas, cada una con el ID y el título de la historia."""
    start = min(r.segments, key=lambda s: time_to_seconds(s.start)).start
    end = max(r.segments, key=lambda s: time_to_seconds(s.end)).end

    def pieza(text: str, desde: str = start, hasta: str = end) -> Fragmento:
        return Fragmento(
            type="record",
            story_id=r.story_id,
            minuto_inicio=desde,
            minuto_fin=hasta,
            text=f"{r.story_id} {r.title}. {text}",
        )

    fragmentos = [pieza(f"Resumen: {r.summary}")]
    fragmentos += [pieza(f"Comportamiento esperado: {c}") for c in r.expected_behavior]
    fragmentos += [
        pieza(f"Caso de prueba: {c.description}", c.minute, c.minute) for c in r.test_cases
    ]
    fragmentos += [pieza(f"Caso borde: {c}") for c in r.edge_cases]
    fragmentos += [pieza(f"Pregunta abierta: {p}") for p in r.open_questions]
    return fragmentos


# --- Postgres ----------------------------------------------------------------------------


def _intervalo(t: str | None) -> timedelta | None:
    return None if t is None else timedelta(seconds=time_to_seconds(t))


def _tiempo(intervalo: timedelta | None) -> str | None:
    return None if intervalo is None else seconds_to_time(int(intervalo.total_seconds()))


def _guardar_fila_reunion(conexion: Conexion, reunion: DatosReunion) -> None:
    conexion.execute(
        """
        INSERT INTO reuniones (id, fecha, participantes, ruta_video, ruta_transcript, procesada_en)
        VALUES (%s, %s, %s, %s, %s, now())
        ON CONFLICT (id) DO UPDATE SET
            fecha = EXCLUDED.fecha,
            participantes = EXCLUDED.participantes,
            ruta_video = EXCLUDED.ruta_video,
            ruta_transcript = EXCLUDED.ruta_transcript,
            procesada_en = EXCLUDED.procesada_en
        """,
        (
            reunion.id,
            reunion.meeting_date,
            reunion.participantes,
            reunion.ruta_video,
            reunion.ruta_transcript,
        ),
    )


def _reemplazar_eventos(conexion: Conexion, meeting_id: str, linea: Timeline) -> None:
    conexion.execute("DELETE FROM eventos WHERE reunion_id = %s", (meeting_id,))
    with conexion.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO eventos (reunion_id, t, tipo, datos) VALUES (%s, %s, %s, %s)",
            [
                (meeting_id, _intervalo(e.t), e.type, Jsonb(e.model_dump(mode="json")))
                for e in linea.events
            ],
        )


def guardar_eventos(conexion: Conexion, reunion: DatosReunion, linea: Timeline) -> None:
    """RF-06: guarda la línea de tiempo en ``eventos`` antes de llamar al agente."""
    with conexion.transaction():
        _guardar_fila_reunion(conexion, reunion)
        _reemplazar_eventos(conexion, reunion.id, linea)


def guardar_reunion(
    conexion: Conexion,
    reunion: DatosReunion,
    linea: Timeline,
    registros: list[ValidatedRecord],
    fragmentos: list[Fragmento],
    vectores: list[list[float]],
    modelo_embedding: str,
) -> ResumenGuardado:
    """Reemplaza todo lo de una reunión en **una sola transacción** (RF-09)."""
    if len(vectores) != len(fragmentos):
        raise ValueError("Debe haber un vector por fragmento")

    with conexion.transaction():
        _guardar_fila_reunion(conexion, reunion)
        conexion.execute("DELETE FROM registros_historia WHERE reunion_id = %s", (reunion.id,))
        conexion.execute("DELETE FROM fragmentos WHERE reunion_id = %s", (reunion.id,))
        _reemplazar_eventos(conexion, reunion.id, linea)

        with conexion.cursor() as cursor:
            # La historia es una entidad que vive entre reuniones: se crea la primera
            # vez y su título se actualiza con el de la reunión más reciente procesada.
            cursor.executemany(
                """
                INSERT INTO historias (id, titulo) VALUES (%s, %s)
                ON CONFLICT (id) DO UPDATE SET titulo = EXCLUDED.titulo
                """,
                [(v.record.story_id, v.record.title) for v in registros],
            )
            cursor.executemany(
                """
                INSERT INTO registros_historia (historia_id, reunion_id, datos, revision)
                VALUES (%s, %s, %s, %s)
                """,
                [
                    (
                        v.record.story_id,
                        reunion.id,
                        Jsonb(v.record.model_dump(mode="json")),
                        v.needs_review,
                    )
                    for v in registros
                ],
            )
            cursor.executemany(
                """
                INSERT INTO fragmentos (id, reunion_id, historia_id, tipo, minuto_inicio,
                                        minuto_fin, texto, embedding, modelo_embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)
                """,
                [
                    (
                        uuid.uuid4(),
                        reunion.id,
                        f.story_id,
                        f.type,
                        _intervalo(f.minuto_inicio),
                        _intervalo(f.minuto_fin),
                        f.text,
                        str(vector),
                        modelo_embedding,
                    )
                    for f, vector in zip(fragmentos, vectores, strict=True)
                ],
            )

    return ResumenGuardado(
        meeting_id=reunion.id,
        registros=len(registros),
        in_review=sum(1 for v in registros if v.needs_review),
        events=len(linea.events),
        fragmentos=len(fragmentos),
    )


def buscar(
    conexion: Conexion,
    vector: list[float],
    modelo_embedding: str,
    limite: int = 8,
    story_id: str | None = None,
    meeting_id: str | None = None,
    fragment_type: TipoFragmento | None = None,
) -> list[FragmentoEncontrado]:
    """Búsqueda semántica por distancia coseno, con filtros opcionales.

    Solo compara contra fragmentos del mismo ``modelo_embedding``: vectores de
    modelos distintos no son comparables entre sí.
    """
    condiciones = ["f.modelo_embedding = %(modelo)s"]
    parametros: dict[str, Any] = {
        "vector": str(vector),
        "modelo": modelo_embedding,
        "limite": limite,
    }
    if story_id is not None:
        condiciones.append("f.historia_id = %(historia_id)s")
        parametros["historia_id"] = story_id
    if meeting_id is not None:
        condiciones.append("f.reunion_id = %(reunion_id)s")
        parametros["reunion_id"] = meeting_id
    if fragment_type is not None:
        condiciones.append("f.tipo = %(tipo)s")
        parametros["tipo"] = fragment_type

    consulta = f"""
        SELECT f.tipo, f.historia_id, f.minuto_inicio, f.minuto_fin, f.texto,
               f.reunion_id, r.fecha, f.embedding <=> %(vector)s::vector AS distancia
        FROM fragmentos f JOIN reuniones r ON r.id = f.reunion_id
        WHERE {" AND ".join(condiciones)}
        ORDER BY distancia
        LIMIT %(limite)s
    """  # las condiciones son texto fijo; los valores van como parámetros
    filas = conexion.execute(consulta, parametros).fetchall()
    return [
        FragmentoEncontrado(
            type=fila[0],
            story_id=fila[1],
            minuto_inicio=_tiempo(fila[2]),
            minuto_fin=_tiempo(fila[3]),
            text=fila[4],
            meeting_id=fila[5],
            meeting_date=fila[6],
            distancia=float(fila[7]),
        )
        for fila in filas
    ]


# --- Lecturas para el agente de QA y la API (fase 5) --------------------------------------
# Todas son SELECT. El agente las usa a través de herramientas_qa.py, que además
# las corre dentro de una transacción READ ONLY.


class ResumenHistoria(BaseModel):
    id: str
    title: str
    reuniones: list[str]
    in_review: bool  # alguno de sus registros está marcado para revisión


class RegistroEnReunion(BaseModel):
    meeting_id: str
    meeting_date: date
    needs_review: bool
    record: StoryRecord


class Captura(BaseModel):
    meeting_id: str
    meeting_date: date
    t: Time | None
    frame: str
    description: str | None


class ResumenReunion(BaseModel):
    id: str
    meeting_date: date
    participantes: list[str]
    procesada_en: datetime | None
    stories: list[str]
    tiene_video: bool


def listar_historias(conexion: Conexion) -> list[ResumenHistoria]:
    filas = conexion.execute(
        """
        SELECT h.id, h.titulo,
               array_agg(r.reunion_id ORDER BY m.fecha, r.reunion_id),
               bool_or(r.revision)
        FROM historias h
        JOIN registros_historia r ON r.historia_id = h.id
        JOIN reuniones m ON m.id = r.reunion_id
        GROUP BY h.id, h.titulo
        ORDER BY (substring(h.id FROM 4))::int
        """
    ).fetchall()
    return [ResumenHistoria(id=f[0], title=f[1], reuniones=f[2], in_review=f[3]) for f in filas]


def obtener_registros(conexion: Conexion, story_id: str) -> list[RegistroEnReunion]:
    """Historial de una historia: un registro por reunión, de la más antigua a la más reciente."""
    filas = conexion.execute(
        """
        SELECT r.reunion_id, m.fecha, r.revision, r.datos
        FROM registros_historia r JOIN reuniones m ON m.id = r.reunion_id
        WHERE r.historia_id = %s
        ORDER BY m.fecha, r.reunion_id
        """,
        (story_id,),
    ).fetchall()
    return [
        RegistroEnReunion(
            meeting_id=f[0],
            meeting_date=f[1],
            needs_review=f[2],
            record=StoryRecord.model_validate(f[3]),
        )
        for f in filas
    ]


def obtener_capturas(conexion: Conexion, story_id: str) -> list[Captura]:
    """Capturas clave de una historia, con su minuto y descripción tomados de ``eventos``."""
    filas = conexion.execute(
        """
        SELECT r.reunion_id, m.fecha, captura.frame, e.t, e.datos ->> 'description'
        FROM registros_historia r
        JOIN reuniones m ON m.id = r.reunion_id
        CROSS JOIN LATERAL jsonb_array_elements_text(r.datos -> 'key_screenshots') AS captura(frame)
        LEFT JOIN eventos e
               ON e.reunion_id = r.reunion_id AND e.tipo = 'screen'
              AND e.datos ->> 'frame' = captura.frame
        WHERE r.historia_id = %s
        ORDER BY m.fecha, r.reunion_id, e.t
        """,
        (story_id,),
    ).fetchall()
    return [
        Captura(meeting_id=f[0], meeting_date=f[1], frame=f[2], t=_tiempo(f[3]), description=f[4])
        for f in filas
    ]


def listar_reuniones(conexion: Conexion) -> list[ResumenReunion]:
    filas = conexion.execute(
        """
        SELECT m.id, m.fecha, m.participantes, m.procesada_en,
               coalesce(array_agg(r.historia_id ORDER BY r.historia_id)
                        FILTER (WHERE r.historia_id IS NOT NULL), '{}'),
               m.ruta_video IS NOT NULL
        FROM reuniones m LEFT JOIN registros_historia r ON r.reunion_id = m.id
        GROUP BY m.id
        ORDER BY m.fecha DESC, m.id
        """
    ).fetchall()
    return [
        ResumenReunion(
            id=f[0],
            meeting_date=f[1],
            participantes=f[2],
            procesada_en=f[3],
            stories=f[4],
            tiene_video=f[5],
        )
        for f in filas
    ]


class MarcasDelEntorno(BaseModel):
    """Lo que el pipeline dejó en la base y que el agente de QA lee para orientarse.

    Es la coordinación por estigmergia: el estructurador y el agente de QA no se
    hablan; el primero deja marcas (registros, revisiones, tramos sin historia,
    fragmentos con su modelo de embeddings) y el segundo las percibe.
    """

    reuniones: list[ResumenReunion]
    stories: list[ResumenHistoria]
    tramos_sin_historia: int
    modelos_embedding: list[str]


def marcas_del_entorno(conexion: Conexion) -> MarcasDelEntorno:
    fila = conexion.execute(
        """
        SELECT count(*) FILTER (WHERE historia_id IS NULL),
               coalesce(array_agg(DISTINCT modelo_embedding), '{}')
        FROM fragmentos
        """
    ).fetchone()
    sin_historia, modelos = (0, []) if fila is None else (fila[0], fila[1])
    return MarcasDelEntorno(
        reuniones=listar_reuniones(conexion),
        stories=listar_historias(conexion),
        tramos_sin_historia=sin_historia,
        modelos_embedding=[m for m in modelos if m],
    )


def ruta_video(conexion: Conexion, meeting_id: str) -> str | None:
    fila = conexion.execute(
        "SELECT ruta_video FROM reuniones WHERE id = %s", (meeting_id,)
    ).fetchone()
    return None if fila is None else fila[0]


# --- Conversaciones de QA (las escribe la API, nunca el agente) ------------------------------


class HerramientaUsada(BaseModel):
    """Registro de una llamada a herramienta, guardado junto a la respuesta (RF-10)."""

    nombre: str
    argumentos: dict[str, Any]
    resultados: int | None = None  # cuántos elementos devolvió
    error: str | None = None


class MensajeConversacion(BaseModel):
    rol: Literal["usuario", "asistente"]
    text: str
    herramientas: list[HerramientaUsada] = []
    en: datetime


class Conversacion(BaseModel):
    id: uuid.UUID
    creada_en: datetime
    mensajes: list[MensajeConversacion]


class ResumenConversacion(BaseModel):
    """Una conversación en la lista para retomarla. ``titulo`` es su primera pregunta."""

    id: uuid.UUID
    creada_en: datetime
    actualizada_en: datetime
    title: str
    mensajes: int


def listar_conversaciones(conexion: Conexion, limite: int = 50) -> list[ResumenConversacion]:
    """Las conversaciones con mensajes, de la más reciente a la más antigua.

    Las vacías (creadas pero sin respuesta guardada) no se listan: no hay nada
    que retomar.
    """
    filas = conexion.execute(
        """
        SELECT id, creada_en,
               coalesce((mensajes -> -1 ->> 'en')::timestamptz, creada_en) AS actualizada_en,
               mensajes -> 0 ->> 'text',
               jsonb_array_length(mensajes)
        FROM conversaciones_qa
        WHERE jsonb_array_length(mensajes) > 0
        ORDER BY actualizada_en DESC, id
        LIMIT %s
        """,
        (limite,),
    ).fetchall()
    return [
        ResumenConversacion(
            id=f[0], creada_en=f[1], actualizada_en=f[2], title=f[3] or "", mensajes=f[4]
        )
        for f in filas
    ]


def crear_conversacion(conexion: Conexion) -> uuid.UUID:
    identificador = uuid.uuid4()
    with conexion.transaction():
        conexion.execute(
            "INSERT INTO conversaciones_qa (id, mensajes) VALUES (%s, '[]'::jsonb)",
            (identificador,),
        )
    return identificador


def obtener_conversacion(conexion: Conexion, identificador: uuid.UUID) -> Conversacion | None:
    fila = conexion.execute(
        "SELECT id, creada_en, mensajes FROM conversaciones_qa WHERE id = %s", (identificador,)
    ).fetchone()
    if fila is None:
        return None
    return Conversacion(id=fila[0], creada_en=fila[1], mensajes=fila[2])


def agregar_mensajes(
    conexion: Conexion, identificador: uuid.UUID, mensajes: list[MensajeConversacion]
) -> None:
    nuevos = [m.model_dump(mode="json") for m in mensajes]
    with conexion.transaction():
        cursor = conexion.execute(
            "UPDATE conversaciones_qa SET mensajes = mensajes || %s WHERE id = %s",
            (Jsonb(nuevos), identificador),
        )
        if cursor.rowcount != 1:
            raise LookupError(f"No existe la conversación {identificador}")
