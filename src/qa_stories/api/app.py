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
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from qa_stories.agents import qa as agente_qa
from qa_stories.agents.client import ErrorDelModelo, crear_modelo_chat
from qa_stories.agents.qa_tools import conexion_compartida, crear_herramientas
from qa_stories.config import Configuracion, activar_trazas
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


class Servicios:
    """Dependencias externas de la API. Los constructores se llaman la primera vez que se usan."""

    def __init__(
        self,
        config: Configuracion,
        fabrica_conexion: Callable[[], DbConnection],
        fabrica_modelo: Callable[[], BaseChatModel],
        fabrica_embeddings: Callable[[], EmbeddingGenerator],
    ) -> None:
        self.config = config
        self._fabrica_conexion = fabrica_conexion
        self._fabrica_modelo = fabrica_modelo
        self._fabrica_embeddings = fabrica_embeddings
        self._modelo: BaseChatModel | None = None
        self._embeddings: EmbeddingGenerator | None = None

    @classmethod
    def from_config(cls, config: Configuracion) -> "Servicios":
        activar_trazas()
        return cls(
            config,
            fabrica_conexion=lambda: connect(config.requerir("database_url")),
            fabrica_modelo=lambda: crear_modelo_chat(config, "qa"),
            fabrica_embeddings=lambda: RemoteEmbeddings.from_config(config),
        )

    @contextmanager
    def connection(self) -> Iterator[DbConnection]:
        connection = self._fabrica_conexion()
        try:
            yield connection
        finally:
            connection.close()

    @property
    def model(self) -> BaseChatModel:
        if self._modelo is None:
            self._modelo = self._fabrica_modelo()
        return self._modelo

    @property
    def embeddings(self) -> EmbeddingGenerator:
        if self._embeddings is None:
            self._embeddings = self._fabrica_embeddings()
        return self._embeddings


def _servicios(request: Request) -> Servicios:
    servicios: Servicios = request.app.state.servicios
    return servicios


def _conexion(servicios: Annotated[Servicios, Depends(_servicios)]) -> Iterator[DbConnection]:
    with servicios.connection() as connection:
        yield connection


ConexionDep = Annotated[DbConnection, Depends(_conexion)]
ServiciosDep = Annotated[Servicios, Depends(_servicios)]


# --- Esquemas de la API ---------------------------------------------------------------------


class HistoriaDetalle(BaseModel):
    id: str
    title: str
    records: list[MeetingRecord]  # uno por reunión, de la más antigua a la más reciente
    capturas: list[Screenshot]


class EntradaChat(BaseModel):
    mensaje: str = Field(min_length=1, max_length=4000)
    conversacion_id: uuid.UUID | None = None


# --- Aplicación ------------------------------------------------------------------------------


def crear_app(servicios: Servicios | None = None) -> FastAPI:
    servicios = servicios or Servicios.from_config(Configuracion())

    @asynccontextmanager
    async def ciclo_de_vida(_: FastAPI) -> AsyncIterator[None]:
        # Las migraciones se aplican una vez al arrancar, no en cada petición.
        with servicios.connection() as connection:
            apply_migrations(connection)
        yield

    app = FastAPI(
        title="QA de historias de usuario",
        description="Historias, reuniones y chat de QA con citas al minuto.",
        version="0.1.0",
        lifespan=ciclo_de_vida,
    )
    app.state.servicios = servicios

    @app.get("/historias", response_model=list[StorySummary], tags=["historias"])
    def listar_historias(connection: ConexionDep) -> list[StorySummary]:
        return repositories.list_stories(connection)

    @app.get("/historias/{story_id}", response_model=HistoriaDetalle, tags=["historias"])
    def obtener_historia(story_id: str, connection: ConexionDep) -> HistoriaDetalle:
        records = repositories.get_records(connection, story_id)
        if not records:
            raise HTTPException(404, f"No existe la historia {story_id}")
        return HistoriaDetalle(
            id=story_id,
            title=records[-1].record.title,
            records=records,
            capturas=repositories.get_screenshots(connection, story_id),
        )

    @app.get("/reuniones", response_model=list[MeetingSummary], tags=["reuniones"])
    def listar_reuniones(connection: ConexionDep) -> list[MeetingSummary]:
        return repositories.list_meetings(connection)

    @app.get("/reuniones/{meeting_id}/video", tags=["reuniones"])
    def video(meeting_id: str, connection: ConexionDep, servicios: ServiciosDep) -> FileResponse:
        """El MP4 de la reunión. La web enlaza ``/reuniones/<id>/video#t=<segundos>``."""
        relativa = repositories.video_path(connection, meeting_id)
        if relativa is None:
            raise HTTPException(404, f"La reunión {meeting_id} no tiene video")
        base = servicios.config.dir_datos.resolve()
        ruta = (base / relativa).resolve()
        if not ruta.is_relative_to(base) or not ruta.is_file():
            raise HTTPException(404, f"No se encontró el video de {meeting_id}")
        return FileResponse(ruta, media_type="video/mp4")

    @app.get("/conversaciones", response_model=list[ConversationSummary], tags=["chat"])
    def listar_conversaciones(
        connection: ConexionDep, limite: Annotated[int, Query(ge=1, le=200)] = 50
    ) -> list[ConversationSummary]:
        """Conversaciones guardadas, de la más reciente a la más antigua, para retomarlas."""
        return repositories.list_conversations(connection, limite)

    @app.get("/conversaciones/{conversacion_id}", response_model=Conversation, tags=["chat"])
    def obtener_conversacion(conversacion_id: uuid.UUID, connection: ConexionDep) -> Conversation:
        conversacion = repositories.get_conversation(connection, conversacion_id)
        if conversacion is None:
            raise HTTPException(404, "No existe esa conversación")
        return conversacion

    @app.post(
        "/chat",
        tags=["chat"],
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    def chat(entrada: EntradaChat, servicios: ServiciosDep) -> StreamingResponse:
        """Pregunta al agente de QA. Responde en streaming (SSE) y guarda la conversación."""
        with servicios.connection() as connection:
            if entrada.conversacion_id is None:
                conversacion_id = repositories.create_conversation(connection)
                previos: list[ConversationMessage] = []
            else:
                existente = repositories.get_conversation(connection, entrada.conversacion_id)
                if existente is None:
                    raise HTTPException(404, "No existe esa conversación")
                conversacion_id, previos = existente.id, existente.messages

        return StreamingResponse(
            _flujo_chat(servicios, conversacion_id, entrada.mensaje, previos),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # La web se sirve al final para que no tape las rutas de la API.
    dir_web = servicios.config.dir_web
    if dir_web.is_dir():
        app.mount("/", StaticFiles(directory=dir_web, html=True), name="web")
    else:
        log.warning("no se encontró la carpeta de la web", extra={"dir_web": str(dir_web)})

    return app


def _sse(evento: str, datos: Any) -> str:
    return f"event: {evento}\ndata: {json.dumps(datos, ensure_ascii=False, default=str)}\n\n"


def _flujo_chat(
    servicios: Servicios,
    conversacion_id: uuid.UUID,
    pregunta: str,
    previos: list[ConversationMessage],
) -> Iterator[str]:
    """Corre el agente, reenvía sus eventos y al final guarda pregunta y respuesta."""
    yield _sse("conversacion", {"id": str(conversacion_id)})
    config = servicios.config
    pregunta_registrada = ConversationMessage(role="user", text=pregunta, at=datetime.now(UTC))
    with servicios.connection() as connection:
        try:
            embeddings = servicios.embeddings

            fabrica = conexion_compartida(connection)

            agente = agente_qa.construir_agente(
                servicios.model,
                crear_herramientas(fabrica, embeddings),
                fabrica,
                embeddings.model,
                config.max_rondas_qa,
                config.max_reintentos_llm,
            )
            for evento in agente_qa.responder(
                pregunta, previos, agente, {"conversacion_id": str(conversacion_id)}
            ):
                if isinstance(evento, agente_qa.EventoTexto):
                    yield _sse("texto", {"texto": evento.text})
                elif isinstance(evento, agente_qa.EventoHerramienta):
                    yield _sse("herramienta", evento.herramienta.model_dump(mode="json"))
                else:
                    respuesta = ConversationMessage(
                        role="assistant",
                        text=evento.text,
                        tools=evento.tools,
                        at=datetime.now(UTC),
                    )
                    repositories.add_messages(
                        connection, conversacion_id, [pregunta_registrada, respuesta]
                    )
                    yield _sse(
                        "fin",
                        {
                            "texto": evento.text,
                            "herramientas": [h.model_dump(mode="json") for h in evento.tools],
                        },
                    )
        except Exception as error:  # el cliente ya recibió 200: el error viaja como evento
            log.exception("falló el chat")
            mensaje = (
                str(error)
                if isinstance(error, ErrorDelModelo | EmbeddingsError)
                else "Error interno del servidor"
            )
            repositories.add_messages(
                connection,
                conversacion_id,
                [
                    pregunta_registrada,
                    ConversationMessage(
                        role="assistant", text=f"[Error] {mensaje}", at=datetime.now(UTC)
                    ),
                ],
            )
            yield _sse("error", {"mensaje": mensaje})
