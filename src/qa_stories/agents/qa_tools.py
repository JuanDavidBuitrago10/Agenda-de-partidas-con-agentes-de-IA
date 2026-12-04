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

from qa_stories.domain.models import STORY_ID_PATTERN, time_to_seconds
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


# A stretch longer than this would flood the model with a whole meeting.
MAX_MOMENT_S = 300


class MomentArgs(_Args):
    meeting_id: str = Field(min_length=1, description="Reunión, por ejemplo vid-0639925e93dc")
    minute: str = Field(
        pattern=r"^\d{2}:\d{2}:\d{2}$", description="Minuto central, hh:mm:ss desde el inicio"
    )
    seconds_before: int = Field(default=60, ge=0, le=MAX_MOMENT_S)
    seconds_after: int = Field(default=60, ge=0, le=MAX_MOMENT_S)


TOOL_NAMES = ("listar_historias", "obtener_historia", "buscar", "ver_capturas", "ver_momento")

ToolResult = tuple[str, ToolUse]


# --- Ejecución de solo lectura -------------------------------------------------------------


def in_read_only[T](factory: ConnectionFactory, query: Callable[[DbConnection], T]) -> T:
    """Corre ``consulta`` dentro de una transacción ``READ ONLY``."""
    with factory() as connection, connection.transaction():
        connection.execute("SET TRANSACTION READ ONLY")
        return query(connection)


def _result(name: str, arguments: _Args, data: Any) -> ToolResult:
    count = len(data) if isinstance(data, list) else None
    if isinstance(data, dict) and "registros" in data:
        count = len(data["registros"])
    if isinstance(data, dict) and "eventos" in data:
        count = len(data["eventos"])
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
    """The five tools, bound to a connection source and to the embeddings."""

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
        """Búsqueda en lo dicho y mostrado en las reuniones (y en los tramos que no se
        asignaron a ninguna historia), por significado y por palabras exactas a la vez. Para
        rutas, IDs, nombres de campos o de pantallas, escribe el término literal (por ejemplo
        GetUpcommingTrip o x-net-application-id); para temas, una frase. Devuelve fragmentos
        con reunión, fecha, minuto, historia (null si no se asignó) y matched_by: semantic,
        exact o ambos."""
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
                text=args.text,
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

    @tool("ver_momento", args_schema=MomentArgs, response_format="content_and_artifact")
    def see_moment(
        meeting_id: str, minute: str, seconds_before: int = 60, seconds_after: int = 60
    ) -> ToolResult:
        """Lo que se dijo (con quién lo dijo) y lo que se veía en pantalla alrededor de un
        minuto de una reunión, en orden. Úsala después de buscar u obtener_historia para
        entender un minuto citado: une la voz con la pantalla de ese momento, incluso lo que
        se mostró sin decirse. Incluye la pantalla que ya estaba visible al empezar el tramo."""
        args = MomentArgs(
            meeting_id=meeting_id,
            minute=minute,
            seconds_before=seconds_before,
            seconds_after=seconds_after,
        )
        center = time_to_seconds(args.minute)
        events = in_read_only(
            factory,
            lambda c: repositories.get_moment(
                c, args.meeting_id, center - args.seconds_before, center + args.seconds_after
            ),
        )
        data: Any = [e.model_dump(mode="json", exclude_none=True) for e in events]
        if not events:
            data = {"eventos": [], "note": "No hay eventos en ese tramo o la reunión no existe."}
        return _result("ver_momento", args, data)

    return [list_stories, get_story, search, view_screenshots, see_moment]
