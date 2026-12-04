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
``search``) se calcula fuera de él y sigue en paralelo.
"""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from qa_stories.agents.client import ModelError
from qa_stories.agents.model_catalog import BudgetExceeded, UnknownModel
from qa_stories.agents.specialists import MAX_CLIP_S, SpecialistError, Specialists
from qa_stories.domain.models import STORY_ID_PATTERN, time_to_seconds
from qa_stories.persistence import repositories
from qa_stories.persistence.embeddings import EmbeddingGenerator
from qa_stories.persistence.repositories import DbConnection, EnvironmentMarks, ToolUse

ConnectionFactory = Callable[[], AbstractContextManager[DbConnection]]

# What a specialist may fail with. It goes back to the agent as data, so it can
# pick another model or answer with what it has; the conversation does not break.
SPECIALIST_ERRORS = (
    SpecialistError,
    UnknownModel,
    BudgetExceeded,
    ModelError,
    FileNotFoundError,
    PermissionError,
)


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


class ScreenArgs(_Args):
    meeting_id: str = Field(min_length=1, description="Reunión, por ejemplo vid-0639925e93dc")
    minute: str = Field(
        pattern=r"^\d{2}:\d{2}:\d{2}$",
        description="Minuto hh:mm:ss; se analiza la pantalla visible en ese momento",
    )
    question: str = Field(min_length=3, description="Qué debe leer o responder sobre la imagen")
    model: str | None = Field(
        default=None, description="Modelo del catálogo con visión; sin él, el más económico"
    )


class ListenArgs(_Args):
    meeting_id: str = Field(min_length=1, description="Reunión, por ejemplo vid-0639925e93dc")
    start: str = Field(pattern=r"^\d{2}:\d{2}:\d{2}$", description="Inicio hh:mm:ss")
    end: str = Field(
        pattern=r"^\d{2}:\d{2}:\d{2}$", description=f"Fin hh:mm:ss (máximo {MAX_CLIP_S} s)"
    )
    model: str | None = Field(
        default=None, description="Modelo del catálogo de transcripción; sin él, el más económico"
    )


BASE_TOOL_NAMES = ("list_stories", "get_story", "search", "get_screenshots", "see_moment")
SPECIALIST_TOOL_NAMES = ("analyze_screen", "listen_clip")
TOOL_NAMES = BASE_TOOL_NAMES + SPECIALIST_TOOL_NAMES

ToolResult = tuple[str, ToolUse]


# --- Ejecución de solo lectura -------------------------------------------------------------


def in_read_only[T](factory: ConnectionFactory, query: Callable[[DbConnection], T]) -> T:
    """Corre ``consulta`` dentro de una transacción ``READ ONLY``."""
    with factory() as connection, connection.transaction():
        connection.execute("SET TRANSACTION READ ONLY")
        return query(connection)


def _result(name: str, arguments: _Args, data: Any) -> ToolResult:
    count = len(data) if isinstance(data, list) else None
    if isinstance(data, dict) and "records" in data:
        count = len(data["records"])
    if isinstance(data, dict) and "events" in data:
        count = len(data["events"])
    if isinstance(data, dict) and "answer" in data:
        count = 1
    if isinstance(data, dict) and "phrases" in data:
        count = len(data["phrases"])
    # A specialist's refusal (budget, model, missing file) is recorded as an error,
    # though it reaches the agent as data so it can adapt.
    error = data.get("error") if isinstance(data, dict) else None
    return (
        json.dumps(data, ensure_ascii=False, default=str),
        ToolUse(
            name=name,
            arguments=arguments.model_dump(exclude_none=True),
            results=0 if error else count,
            error=error,
        ),
    )


def read_marks(factory: ConnectionFactory) -> EnvironmentMarks:
    """Marcas que dejó el pipeline (estigmergia), leídas en solo lectura."""
    return in_read_only(factory, repositories.environment_marks)


# --- Herramientas ----------------------------------------------------------------------------


def create_tools(
    factory: ConnectionFactory,
    embeddings: EmbeddingGenerator,
    specialists: Specialists | None = None,
) -> list[BaseTool]:
    """The read-only tools, bound to a connection source and to the embeddings.

    With ``specialists``, also the tools that go back to the original screen or
    audio, each only if it is allowed. Tools are built per question, so the
    specialists' budget here is that question's budget.
    """

    @tool(
        "list_stories",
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
        return _result("list_stories", ListStoriesArgs(), data)

    @tool("get_story", args_schema=StoryArgs, response_format="content_and_artifact")
    def get_story(story_id: str) -> ToolResult:
        """Devuelve el registro completo de una historia en cada reunión: segmentos, resumen,
        comportamiento esperado, casos de prueba con su minuto, casos borde, preguntas
        abiertas, confianza y si está marcado para revisión."""
        args = StoryArgs(story_id=story_id)
        records = in_read_only(factory, lambda c: repositories.get_records(c, args.story_id))
        data: dict[str, Any] = {
            "story_id": args.story_id,
            "records": [r.model_dump(mode="json") for r in records],
        }
        if not records:
            data["note"] = "Esa historia no está en las reuniones registradas."
        return _result("get_story", args, data)

    @tool("search", args_schema=SearchArgs, response_format="content_and_artifact")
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
        return _result("search", args, [f.model_dump(mode="json") for f in found])

    @tool("get_screenshots", args_schema=StoryArgs, response_format="content_and_artifact")
    def view_screenshots(story_id: str) -> ToolResult:
        """Lista las capturas de pantalla clave de una historia, con reunión, minuto y
        descripción."""
        args = StoryArgs(story_id=story_id)
        screenshots = in_read_only(
            factory, lambda c: repositories.get_screenshots(c, args.story_id)
        )
        return _result("get_screenshots", args, [c.model_dump(mode="json") for c in screenshots])

    @tool("see_moment", args_schema=MomentArgs, response_format="content_and_artifact")
    def see_moment(
        meeting_id: str, minute: str, seconds_before: int = 60, seconds_after: int = 60
    ) -> ToolResult:
        """Lo que se dijo (con quién lo dijo) y lo que se veía en pantalla alrededor de un
        minuto de una reunión, en orden. Úsala después de search o get_story para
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
            data = {"events": [], "note": "No hay eventos en ese tramo o la reunión no existe."}
        return _result("see_moment", args, data)

    tools: list[BaseTool] = [list_stories, get_story, search, view_screenshots, see_moment]
    if specialists is not None:
        tools += _specialist_tools(factory, specialists)
    return tools


def _specialist_tools(factory: ConnectionFactory, specialists: Specialists) -> list[BaseTool]:
    budget = specialists.new_budget()
    tools: list[BaseTool] = []

    @tool("analyze_screen", args_schema=ScreenArgs, response_format="content_and_artifact")
    def look_at_screen(
        meeting_id: str, minute: str, question: str, model: str | None = None
    ) -> ToolResult:
        """Un especialista mira la captura original de la pantalla visible en un minuto y
        responde una pregunta concreta sobre ella con un modelo de visión. Úsala cuando el
        texto de pantalla de search o see_moment esté incompleto, desordenado o
        dudoso, o haga falta algo exacto: una consulta, un código, una tabla, un valor, el
        estado de un botón o el resultado de una prueba. Elige el modelo del catálogo según
        lo difícil de la imagen."""
        args = ScreenArgs(meeting_id=meeting_id, minute=minute, question=question, model=model)
        screen = in_read_only(
            factory,
            lambda c: repositories.screen_at(c, args.meeting_id, time_to_seconds(args.minute)),
        )
        if screen is None or not screen.frame:
            data: dict[str, Any] = {"error": "No hay una captura de pantalla en ese minuto."}
            return _result("analyze_screen", args, data)
        # Only where the screen is from, never its stored description: the analyst must
        # read the image on its own. Given the stored text, it confirmed a digit that the
        # first reading had changed (03:46:41.703 for .107 on a real meeting).
        context = f"Captura de la reunión {args.meeting_id}, minuto {screen.t}."
        try:
            image = specialists.media.frame_bytes(args.meeting_id, screen.frame)
            found = specialists.look_at_screen(budget, image, args.question, context, args.model)
        except SPECIALIST_ERRORS as error:
            data = {"error": str(error), "budget_left": budget.remaining()}
            return _result("analyze_screen", args, data)
        data = {
            "meeting_id": args.meeting_id,
            "screen_minute": screen.t,
            "frame": screen.frame,
            "model": found.model,
            "answer": found.answer,
            "cost_usd": found.cost_usd,
            "budget_left": budget.remaining(),
        }
        return _result("analyze_screen", args, data)

    @tool("listen_clip", args_schema=ListenArgs, response_format="content_and_artifact")
    def listen(meeting_id: str, start: str, end: str, model: str | None = None) -> ToolResult:
        """Un especialista vuelve a transcribir un tramo corto del audio original con un
        modelo de transcripción. Úsala cuando una frase clave de la transcripción se vea
        confusa, cortada o contradictoria, para confirmar qué se dijo exactamente. No
        identifica hablantes: cruza con see_moment para saber quién hablaba."""
        args = ListenArgs(meeting_id=meeting_id, start=start, end=end, model=model)
        try:
            model_id, transcript = specialists.listen(
                budget,
                args.meeting_id,
                time_to_seconds(args.start),
                time_to_seconds(args.end),
                args.model,
            )
        except SPECIALIST_ERRORS as error:
            data: dict[str, Any] = {"error": str(error), "budget_left": budget.remaining()}
            return _result("listen_clip", args, data)
        data = {
            "meeting_id": args.meeting_id,
            "model": model_id,
            "phrases": [p.model_dump() for p in transcript.phrases],
            "cost_usd": transcript.cost_usd,
            "budget_left": budget.remaining(),
        }
        return _result("listen_clip", args, data)

    if specialists.allow_screenshots:
        tools.append(look_at_screen)
    if specialists.allow_audio:
        tools.append(listen)
    return tools
