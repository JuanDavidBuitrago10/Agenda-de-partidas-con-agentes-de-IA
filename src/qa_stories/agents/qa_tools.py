"""Herramientas del agente de QA (RF-10). **Todas son de solo lectura.**

Son ``@tool`` de LangChain cuyos argumentos son modelos Pydantic v2
(``args_schema``): el esquema que ve el modelo y la validación de lo que manda
salen de la misma clase. Si los argumentos son inválidos o la herramienta no
existe, el nodo de herramientas le devuelve el error **al modelo** (para que
corrija) en lugar de romper la conversación.

Solo lectura, en dos capas:

1. Ninguna herramienta llama a funciones de escritura de ``repositorios``.
2. Cada ejecución corre dentro de una transacción ``READ ONLY`` de Postgres: si
   por error una consulta intentara escribir, la base la rechazaría.

Cada herramienta responde ``(contenido, artefacto)``: el contenido (JSON) es
para el modelo; el artefacto (``HerramientaUsada``) es para los eventos y para
guardar junto a la respuesta. Así el registro no depende de volver a parsear lo
que vio el modelo.

La conexión llega como **fábrica** (``FabricaConexion``): la API y la CLI
prestan la conexión de la petición con ``conexion_compartida``; ``langgraph dev``
abre una por llamada.

Por qué ``conexion_compartida`` lleva un candado: cuando el modelo pide varias
herramientas a la vez, el nodo de herramientas de LangGraph las ejecuta **en
paralelo, en hilos**. Una conexión de psycopg no admite dos ``transaction()``
intercalados: el segundo queda anidado como *savepoint* del primero y, si
terminan en otro orden, psycopg lanza ``OutOfOrderTransactionNesting``. El
candado deja pasar una transacción a la vez; lo lento (los embeddings de
``buscar``) se calcula fuera de él y sigue en paralelo.
"""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from qa_stories.domain.models import STORY_ID_PATTERN, TIME_PATTERN
from qa_stories.persistence import repositories
from qa_stories.persistence.embeddings import EmbeddingGenerator
from qa_stories.persistence.repositories import DbConnection, EnvironmentMarks, ToolUse

ConnectionFactory = Callable[[], AbstractContextManager[DbConnection]]


def shared_connection(connection: DbConnection) -> ConnectionFactory:
    """Fábrica que presta siempre ``conexion`` (sin cerrarla), a un usuario a la vez."""
    lock = threading.Lock()

    @contextmanager
    def lend() -> Iterator[DbConnection]:
        with lock:
            yield connection

    return lend


# --- Argumentos (Pydantic v2) -------------------------------------------------------------


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListStoriesArgs(_Args):
    pass


class StoryArgs(_Args):
    story_id: str = Field(
        pattern=STORY_ID_PATTERN, description="ID como 172301 (Azure DevOps) o HU-20"
    )


class SearchArgs(_Args):
    text: str = Field(min_length=1, description="Qué buscar, en lenguaje natural")
    story_id: str | None = Field(
        default=None, pattern=STORY_ID_PATTERN, description="Limitar a una historia"
    )
    meeting_id: str | None = Field(default=None, description="Limitar a una reunión")
    fragment_type: Literal["voice", "screen", "record"] | None = Field(
        default=None,
        description="voz: lo dicho; pantalla: lo mostrado; registro: resumen y casos por historia",
    )
    limit: int = Field(default=8, ge=1, le=20)


class ListMeetingsArgs(_Args):
    pass


class MeetingArgs(_Args):
    meeting_id: str = Field(
        min_length=1,
        max_length=100,
        description="ID de la reunión, tal como lo da listar_reuniones",
    )
    start: str | None = Field(
        default=None,
        pattern=TIME_PATTERN,
        description="Leer la línea de tiempo desde este minuto (hh:mm:ss)",
    )
    end: str | None = Field(
        default=None,
        pattern=TIME_PATTERN,
        description="Leer la línea de tiempo hasta este minuto (hh:mm:ss)",
    )
    limit: int = Field(default=60, ge=1, le=200, description="Máximo de eventos a devolver")


TOOL_NAMES = (
    "listar_reuniones",
    "obtener_reunion",
    "listar_historias",
    "obtener_historia",
    "buscar",
    "ver_capturas",
)

ToolResult = tuple[str, ToolUse]


# --- Ejecución de solo lectura -------------------------------------------------------------


def in_read_only[T](factory: ConnectionFactory, query: Callable[[DbConnection], T]) -> T:
    """Corre ``consulta`` dentro de una transacción ``READ ONLY``."""
    with factory() as connection, connection.transaction():
        connection.execute("SET TRANSACTION READ ONLY")
        return query(connection)


def _result(name: str, arguments: _Args, data: Any, count: int | None = None) -> ToolResult:
    if count is None and isinstance(data, list):
        count = len(data)
    if count is None and isinstance(data, dict) and "registros" in data:
        count = len(data["registros"])
    return (
        json.dumps(data, ensure_ascii=False, default=str),
        ToolUse(
            name=name,
            arguments=arguments.model_dump(exclude_none=True),
            results=count,
        ),
    )


def read_marks(factory: ConnectionFactory) -> EnvironmentMarks:
    """Marcas que dejó el pipeline (estigmergia), leídas en solo lectura."""
    return in_read_only(factory, repositories.environment_marks)


# --- Herramientas ----------------------------------------------------------------------------


def create_tools(factory: ConnectionFactory, embeddings: EmbeddingGenerator) -> list[BaseTool]:
    """Las seis herramientas, ligadas a una fuente de conexiones y a los embeddings."""

    @tool(
        "listar_reuniones",
        args_schema=ListMeetingsArgs,
        response_format="content_and_artifact",
    )
    def list_meetings() -> ToolResult:
        """Lista todas las reuniones registradas, de la más reciente a la más antigua: fecha,
        participantes, historias tratadas, cuántos eventos de voz y pantalla y cuántos
        fragmentos indexados tiene, y su estado (status): structured (estructurada e
        indexada), timeline_only (solo línea de tiempo: sin historias y `buscar` no la
        encuentra) o empty."""
        data = in_read_only(
            factory,
            lambda c: [r.model_dump(mode="json") for r in repositories.list_meetings(c)],
        )
        return _result("listar_reuniones", ListMeetingsArgs(), data)

    @tool("obtener_reunion", args_schema=MeetingArgs, response_format="content_and_artifact")
    def get_meeting(
        meeting_id: str, start: str | None = None, end: str | None = None, limit: int = 60
    ) -> ToolResult:
        """Devuelve el detalle de una reunión: su resumen y estado, las historias tratadas
        con sus segmentos y resumen, los tramos sin historia, y su línea de tiempo (lo
        dicho y lo mostrado, con minuto) entre `start` y `end`. Si la línea de tiempo
        queda cortada, `next_start` dice desde qué minuto seguir leyendo. Sirve también
        para reuniones sin estructurar, donde `buscar` no encuentra nada."""
        args = MeetingArgs(meeting_id=meeting_id, start=start, end=end, limit=limit)

        def query(c: DbConnection) -> dict[str, Any]:
            meeting = repositories.get_meeting(c, args.meeting_id)
            if meeting is None:
                return {
                    "meeting_id": args.meeting_id,
                    "note": "Esa reunión no está registrada. Usa listar_reuniones.",
                }
            # Se pide uno de más para saber si la línea de tiempo quedó cortada.
            events = repositories.meeting_events(
                c, args.meeting_id, args.start, args.end, args.limit + 1
            )
            data: dict[str, Any] = {
                "meeting": meeting.model_dump(mode="json"),
                "stories": [
                    h.model_dump(mode="json")
                    for h in repositories.meeting_stories(c, args.meeting_id)
                ],
                "unassigned_spans": [
                    t.model_dump(mode="json")
                    for t in repositories.meeting_unassigned(c, args.meeting_id)
                ],
                "events": [e.model_dump(mode="json") for e in events[: args.limit]],
                "truncated": len(events) > args.limit,
            }
            if data["truncated"]:
                data["next_start"] = events[args.limit].t
            if meeting.status == "timeline_only":
                data["note"] = (
                    "Reunión sin estructurar: no tiene historias asignadas ni fragmentos "
                    "indexados; solo su línea de tiempo."
                )
            return data

        data = in_read_only(factory, query)
        return _result("obtener_reunion", args, data, count=len(data.get("events", [])))

    @tool(
        "listar_historias",
        args_schema=ListStoriesArgs,
        response_format="content_and_artifact",
    )
    def list_stories() -> ToolResult:
        """Lista todas las historias de usuario registradas, con las reuniones donde se
        discutieron y si alguna está marcada para revisión."""
        data = in_read_only(
            factory,
            lambda c: [h.model_dump(mode="json") for h in repositories.list_stories(c)],
        )
        return _result("listar_historias", ListStoriesArgs(), data)

    @tool("obtener_historia", args_schema=StoryArgs, response_format="content_and_artifact")
    def get_story(story_id: str) -> ToolResult:
        """Devuelve el registro completo de una historia en cada reunión: segmentos, resumen,
        comportamiento esperado, casos de prueba con su minuto, casos borde, preguntas
        abiertas, confianza y si está marcado para revisión."""
        args = StoryArgs(story_id=story_id)
        records = in_read_only(factory, lambda c: repositories.get_records(c, args.story_id))
        data: dict[str, Any] = {
            "historia_id": args.story_id,
            "registros": [r.model_dump(mode="json") for r in records],
        }
        if not records:
            data["note"] = "Esa historia no está en las reuniones registradas."
        return _result("obtener_historia", args, data)

    @tool("buscar", args_schema=SearchArgs, response_format="content_and_artifact")
    def search(
        text: str,
        story_id: str | None = None,
        meeting_id: str | None = None,
        fragment_type: Literal["voice", "screen", "record"] | None = None,
        limit: int = 8,
    ) -> ToolResult:
        """Búsqueda semántica en lo dicho y mostrado en las reuniones (y en los tramos que no
        se asignaron a ninguna historia). Devuelve fragmentos con reunión, fecha, minuto e
        historia (null si no se asignó a ninguna)."""
        args = SearchArgs(
            text=text,
            story_id=story_id,
            meeting_id=meeting_id,
            fragment_type=fragment_type,
            limit=limit,
        )
        # El vector se calcula fuera de la transacción: es una llamada de red.
        vector = embeddings.generate_query(args.text)
        found = in_read_only(
            factory,
            lambda c: repositories.search(
                c,
                vector,
                embeddings.model,
                limit=args.limit,
                story_id=args.story_id,
                meeting_id=args.meeting_id,
                fragment_type=args.fragment_type,
            ),
        )
        return _result("buscar", args, [f.model_dump(mode="json") for f in found])

    @tool("ver_capturas", args_schema=StoryArgs, response_format="content_and_artifact")
    def view_screenshots(story_id: str) -> ToolResult:
        """Lista las capturas de pantalla clave de una historia, con reunión, minuto y
        descripción."""
        args = StoryArgs(story_id=story_id)
        screenshots = in_read_only(
            factory, lambda c: repositories.get_screenshots(c, args.story_id)
        )
        return _result("ver_capturas", args, [c.model_dump(mode="json") for c in screenshots])

    return [list_meetings, get_meeting, list_stories, get_story, search, view_screenshots]
