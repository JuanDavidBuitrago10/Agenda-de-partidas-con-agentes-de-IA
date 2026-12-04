"""API HTTP con FastAPI (RF-11) que además sirve la web de QA (RF-12).

Endpoints: ``GET /historias``, ``GET /historias/{id}``, ``GET /reuniones``,
``POST /chat`` (streaming), ``GET /conversaciones`` y ``GET /conversaciones/{id}``. La documentación
OpenAPI la genera FastAPI en ``/docs``.

Decisiones:

- **La API es código, no agente**: consulta la base, llama al agente de QA y
  **guarda la conversación** (el agente solo emite eventos).
- **Servicios inyectables**: conexión, modelo de chat y embeddings vienen de
  un objeto ``Servicios``. En producción se construyen desde la configuración;
  en las pruebas se reemplazan por dobles.
- **Streaming con Server-Sent Events**: ``POST /chat`` responde
  ``text/event-stream`` con eventos ``conversacion``, ``texto``,
  ``herramienta``, ``fin`` y ``error``. El navegador los lee con ``fetch``.
- **Una conexión por petición**: suficiente para un uso local del equipo de QA.
"""

import json
import logging
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from qa_stories.agents import qa as qa_agent
from qa_stories.agents.client import ModelError, create_chat_model
from qa_stories.agents.qa_tools import create_tools, shared_connection
from qa_stories.agents.specialists import Specialists
from qa_stories.config import Settings, enable_tracing
from qa_stories.persistence import repositories
from qa_stories.persistence.db import apply_migrations, connect
from qa_stories.persistence.embeddings import (
    EmbeddingGenerator,
    EmbeddingsError,
    RemoteEmbeddings,
)
from qa_stories.persistence.repositories import (
    Conversation,
    ConversationMessage,
    ConversationSummary,
    DbConnection,
    MeetingRecord,
    MeetingSummary,
    Screenshot,
    StorySummary,
)

log = logging.getLogger(__name__)


# --- Servicios ----------------------------------------------------------------------------


class Services:
    """Dependencias externas de la API. Los constructores se llaman la primera vez que se usan."""

    def __init__(
        self,
        config: Settings,
        connection_factory: Callable[[], DbConnection],
        model_factory: Callable[[], BaseChatModel],
        embeddings_factory: Callable[[], EmbeddingGenerator],
        specialists_factory: Callable[[], Specialists | None] = lambda: None,
    ) -> None:
        self.config = config
        self._connection_factory = connection_factory
        self._model_factory = model_factory
        self._embeddings_factory = embeddings_factory
        self._specialists_factory = specialists_factory
        self._model: BaseChatModel | None = None
        self._embeddings: EmbeddingGenerator | None = None
        self._specialists: Specialists | None = None
        self._specialists_built = False

    @classmethod
    def from_config(
        cls,
        config: Settings,
        specialists_factory: Callable[[], Specialists | None] = lambda: None,
    ) -> "Services":
        enable_tracing()
        return cls(
            config,
            connection_factory=lambda: connect(config.require("database_url")),
            model_factory=lambda: create_chat_model(config, "qa"),
            embeddings_factory=lambda: RemoteEmbeddings.from_config(config),
            specialists_factory=specialists_factory,
        )

    @property
    def specialists(self) -> Specialists | None:
        """The orchestrator's specialists (phase 5); ``None`` without a model catalog."""
        if not self._specialists_built:
            self._specialists = self._specialists_factory()
            self._specialists_built = True
        return self._specialists

    @contextmanager
    def connection(self) -> Iterator[DbConnection]:
        connection = self._connection_factory()
        try:
            yield connection
        finally:
            connection.close()

    @property
    def model(self) -> BaseChatModel:
        if self._model is None:
            self._model = self._model_factory()
        return self._model

    @property
    def embeddings(self) -> EmbeddingGenerator:
        if self._embeddings is None:
            self._embeddings = self._embeddings_factory()
        return self._embeddings


def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def _connection(services: Annotated[Services, Depends(_services)]) -> Iterator[DbConnection]:
    with services.connection() as connection:
        yield connection


ConnectionDep = Annotated[DbConnection, Depends(_connection)]
ServicesDep = Annotated[Services, Depends(_services)]


# --- Esquemas de la API ---------------------------------------------------------------------


class StoryDetail(BaseModel):
    id: str
    title: str
    records: list[MeetingRecord]  # uno por reunión, de la más antigua a la más reciente
    screenshots: list[Screenshot]


class ChatInput(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: uuid.UUID | None = None


# --- Aplicación ------------------------------------------------------------------------------


def create_app(services: Services | None = None) -> FastAPI:
    services = services or Services.from_config(Settings())

    @asynccontextmanager
    async def app_lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Las migraciones se aplican una vez al arrancar, no en cada petición.
        with services.connection() as connection:
            apply_migrations(connection)
        yield

    app = FastAPI(
        title="QA de historias de usuario",
        description="Historias, reuniones y chat de QA con citas al minuto.",
        version="0.1.0",
        lifespan=app_lifespan,
    )
    app.state.services = services

    @app.get("/stories", response_model=list[StorySummary], tags=["stories"])
    def list_stories(connection: ConnectionDep) -> list[StorySummary]:
        return repositories.list_stories(connection)

    @app.get("/stories/{story_id}", response_model=StoryDetail, tags=["stories"])
    def get_story(story_id: str, connection: ConnectionDep) -> StoryDetail:
        records = repositories.get_records(connection, story_id)
        if not records:
            raise HTTPException(404, f"No existe la historia {story_id}")
        return StoryDetail(
            id=story_id,
            title=records[-1].record.title,
            records=records,
            screenshots=repositories.get_screenshots(connection, story_id),
        )

    @app.get("/meetings", response_model=list[MeetingSummary], tags=["meetings"])
    def list_meetings(connection: ConnectionDep) -> list[MeetingSummary]:
        return repositories.list_meetings(connection)

    @app.get("/meetings/{meeting_id}/video", tags=["meetings"])
    def video(meeting_id: str, connection: ConnectionDep, services: ServicesDep) -> FileResponse:
        """El MP4 de la reunión. La web enlaza ``/meetings/<id>/video#t=<segundos>``."""
        relative = repositories.video_path(connection, meeting_id)
        if relative is None:
            raise HTTPException(404, f"La reunión {meeting_id} no tiene video")
        base = services.config.data_dir.resolve()
        path = (base / relative).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise HTTPException(404, f"No se encontró el video de {meeting_id}")
        return FileResponse(path, media_type="video/mp4")

    @app.get("/conversations", response_model=list[ConversationSummary], tags=["chat"])
    def list_conversations(
        connection: ConnectionDep, limit: Annotated[int, Query(ge=1, le=200)] = 50
    ) -> list[ConversationSummary]:
        """Conversaciones guardadas, de la más reciente a la más antigua, para retomarlas."""
        return repositories.list_conversations(connection, limit)

    @app.get("/conversations/{conversation_id}", response_model=Conversation, tags=["chat"])
    def get_conversation(conversation_id: uuid.UUID, connection: ConnectionDep) -> Conversation:
        conversation = repositories.get_conversation(connection, conversation_id)
        if conversation is None:
            raise HTTPException(404, "No existe esa conversación")
        return conversation

    @app.delete("/conversations/{conversation_id}", status_code=204, tags=["chat"])
    def delete_conversation(conversation_id: uuid.UUID, connection: ConnectionDep) -> Response:
        """Borra una conversación guardada. No se puede deshacer."""
        if not repositories.delete_conversation(connection, conversation_id):
            raise HTTPException(404, "No existe esa conversación")
        return Response(status_code=204)

    @app.post(
        "/chat",
        tags=["chat"],
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    def chat(chat_input: ChatInput, services: ServicesDep) -> StreamingResponse:
        """Pregunta al agente de QA. Responde en streaming (SSE) y guarda la conversación."""
        with services.connection() as connection:
            if chat_input.conversation_id is None:
                conversation_id = repositories.create_conversation(connection)
                previous: list[ConversationMessage] = []
            else:
                existing = repositories.get_conversation(connection, chat_input.conversation_id)
                if existing is None:
                    raise HTTPException(404, "No existe esa conversación")
                conversation_id, previous = existing.id, existing.messages

        return StreamingResponse(
            _chat_stream(services, conversation_id, chat_input.message, previous),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # La web se sirve al final para que no tape las rutas de la API.
    web_dir = services.config.web_dir
    if web_dir.is_dir():
        app.mount("/", RevalidatedStaticFiles(directory=web_dir, html=True), name="web")
    else:
        log.warning("no se encontró la carpeta de la web", extra={"web_dir": str(web_dir)})

    return app


class RevalidatedStaticFiles(StaticFiles):
    """The web's files, with ``Cache-Control: no-cache``.

    Without it the browser reused an old ``app.js`` for a while after an update
    (heuristic caching), so a fix did not show until a forced reload. ``no-cache``
    still caches, but asks the server first: with the ETag, an unchanged file
    costs a 304 with no body.
    """

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _chat_stream(
    services: Services,
    conversation_id: uuid.UUID,
    question: str,
    previous: list[ConversationMessage],
) -> Iterator[str]:
    """Corre el agente, reenvía sus eventos y al final guarda pregunta y respuesta."""
    yield _sse("conversation", {"id": str(conversation_id)})
    config = services.config
    user_message = ConversationMessage(role="user", text=question, at=datetime.now(UTC))
    with services.connection() as connection:
        try:
            embeddings = services.embeddings

            factory = shared_connection(connection)

            specialists = services.specialists
            agent = qa_agent.build_agent(
                services.model,
                create_tools(factory, embeddings, specialists),
                factory,
                embeddings.model,
                config.qa_max_rounds,
                config.max_llm_retries,
                specialists_brief=specialists.brief() if specialists else "",
                max_continuations=config.qa_max_continuations,
            )
            for event in qa_agent.respond(
                question, previous, agent, {"conversation_id": str(conversation_id)}
            ):
                if isinstance(event, qa_agent.TextEvent):
                    yield _sse("text", {"text": event.text})
                elif isinstance(event, qa_agent.ToolEvent):
                    yield _sse("tool", event.tool_use.model_dump(mode="json"))
                else:
                    reply = ConversationMessage(
                        role="assistant",
                        text=event.text,
                        tools=event.tools,
                        at=datetime.now(UTC),
                    )
                    repositories.add_messages(connection, conversation_id, [user_message, reply])
                    yield _sse(
                        "end",
                        {
                            "text": event.text,
                            "tools": [h.model_dump(mode="json") for h in event.tools],
                        },
                    )
        except Exception as error:  # el cliente ya recibió 200: el error viaja como evento
            log.exception("falló el chat")
            message = (
                str(error)
                if isinstance(error, ModelError | EmbeddingsError)
                else "Error interno del servidor"
            )
            repositories.add_messages(
                connection,
                conversation_id,
                [
                    user_message,
                    ConversationMessage(
                        role="assistant", text=f"[Error] {message}", at=datetime.now(UTC)
                    ),
                ],
            )
            yield _sse("error", {"message": message})
