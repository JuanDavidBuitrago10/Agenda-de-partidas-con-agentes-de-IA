"""API HTTP con FastAPI (RF-11) que además sirve la web de QA (RF-12).

Endpoints: ``GET /historias``, ``GET /historias/{id}``, ``GET /reuniones``,
``POST /chat`` (streaming) y ``GET /conversaciones/{id}``. La documentación
OpenAPI la genera FastAPI en ``/docs``.

Decisiones:

- **La API es código, no agente**: consulta la base, llama al agente de QA y
  **guarda la conversación** (el agente solo emite eventos).
- **Servicios inyectables**: conexión, cliente del modelo y embeddings vienen de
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

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from qa_historias.agentes import qa as agente_qa
from qa_historias.agentes.cliente import ClienteLLM, ClienteOpenRouter, ErrorDelModelo
from qa_historias.agentes.herramientas_qa import HerramientasQA
from qa_historias.config import Configuracion
from qa_historias.persistencia import repositorios
from qa_historias.persistencia.db import aplicar_migraciones, conectar
from qa_historias.persistencia.embeddings import EmbeddingsLocales, GeneradorEmbeddings
from qa_historias.persistencia.repositorios import (
    Captura,
    Conexion,
    Conversacion,
    MensajeConversacion,
    RegistroEnReunion,
    ResumenHistoria,
    ResumenReunion,
)

log = logging.getLogger(__name__)


# --- Servicios ----------------------------------------------------------------------------


class Servicios:
    """Dependencias externas de la API. Los constructores se llaman la primera vez que se usan."""

    def __init__(
        self,
        config: Configuracion,
        fabrica_conexion: Callable[[], Conexion],
        fabrica_cliente: Callable[[], ClienteLLM],
        fabrica_embeddings: Callable[[], GeneradorEmbeddings],
    ) -> None:
        self.config = config
        self._fabrica_conexion = fabrica_conexion
        self._fabrica_cliente = fabrica_cliente
        self._fabrica_embeddings = fabrica_embeddings
        self._cliente: ClienteLLM | None = None
        self._embeddings: GeneradorEmbeddings | None = None

    @classmethod
    def desde_configuracion(cls, config: Configuracion) -> "Servicios":
        return cls(
            config,
            fabrica_conexion=lambda: conectar(config.requerir("database_url")),
            fabrica_cliente=lambda: ClienteOpenRouter(
                config.requerir("openrouter_api_key"), config.openrouter_url
            ),
            fabrica_embeddings=lambda: EmbeddingsLocales(config.requerir("modelo_embeddings")),
        )

    @contextmanager
    def conexion(self) -> Iterator[Conexion]:
        conexion = self._fabrica_conexion()
        try:
            yield conexion
        finally:
            conexion.close()

    @property
    def cliente(self) -> ClienteLLM:
        if self._cliente is None:
            self._cliente = self._fabrica_cliente()
        return self._cliente

    @property
    def embeddings(self) -> GeneradorEmbeddings:
        if self._embeddings is None:
            self._embeddings = self._fabrica_embeddings()
        return self._embeddings


def _servicios(request: Request) -> Servicios:
    servicios: Servicios = request.app.state.servicios
    return servicios


def _conexion(servicios: Annotated[Servicios, Depends(_servicios)]) -> Iterator[Conexion]:
    with servicios.conexion() as conexion:
        yield conexion


ConexionDep = Annotated[Conexion, Depends(_conexion)]
ServiciosDep = Annotated[Servicios, Depends(_servicios)]


# --- Esquemas de la API ---------------------------------------------------------------------


class HistoriaDetalle(BaseModel):
    id: str
    titulo: str
    registros: list[RegistroEnReunion]  # uno por reunión, de la más antigua a la más reciente
    capturas: list[Captura]


class EntradaChat(BaseModel):
    mensaje: str = Field(min_length=1, max_length=4000)
    conversacion_id: uuid.UUID | None = None


# --- Aplicación ------------------------------------------------------------------------------


def crear_app(servicios: Servicios | None = None) -> FastAPI:
    servicios = servicios or Servicios.desde_configuracion(Configuracion())

    @asynccontextmanager
    async def ciclo_de_vida(_: FastAPI) -> AsyncIterator[None]:
        # Las migraciones se aplican una vez al arrancar, no en cada petición.
        with servicios.conexion() as conexion:
            aplicar_migraciones(conexion)
        yield

    app = FastAPI(
        title="QA de historias de usuario",
        description="Historias, reuniones y chat de QA con citas al minuto.",
        version="0.1.0",
        lifespan=ciclo_de_vida,
    )
    app.state.servicios = servicios

    @app.get("/historias", response_model=list[ResumenHistoria], tags=["historias"])
    def listar_historias(conexion: ConexionDep) -> list[ResumenHistoria]:
        return repositorios.listar_historias(conexion)

    @app.get("/historias/{historia_id}", response_model=HistoriaDetalle, tags=["historias"])
    def obtener_historia(historia_id: str, conexion: ConexionDep) -> HistoriaDetalle:
        registros = repositorios.obtener_registros(conexion, historia_id)
        if not registros:
            raise HTTPException(404, f"No existe la historia {historia_id}")
        return HistoriaDetalle(
            id=historia_id,
            titulo=registros[-1].registro.titulo,
            registros=registros,
            capturas=repositorios.obtener_capturas(conexion, historia_id),
        )

    @app.get("/reuniones", response_model=list[ResumenReunion], tags=["reuniones"])
    def listar_reuniones(conexion: ConexionDep) -> list[ResumenReunion]:
        return repositorios.listar_reuniones(conexion)

    @app.get("/reuniones/{reunion_id}/video", tags=["reuniones"])
    def video(reunion_id: str, conexion: ConexionDep, servicios: ServiciosDep) -> FileResponse:
        """El MP4 de la reunión. La web enlaza ``/reuniones/<id>/video#t=<segundos>``."""
        relativa = repositorios.ruta_video(conexion, reunion_id)
        if relativa is None:
            raise HTTPException(404, f"La reunión {reunion_id} no tiene video")
        base = servicios.config.dir_datos.resolve()
        ruta = (base / relativa).resolve()
        if not ruta.is_relative_to(base) or not ruta.is_file():
            raise HTTPException(404, f"No se encontró el video de {reunion_id}")
        return FileResponse(ruta, media_type="video/mp4")

    @app.get("/conversaciones/{conversacion_id}", response_model=Conversacion, tags=["chat"])
    def obtener_conversacion(conversacion_id: uuid.UUID, conexion: ConexionDep) -> Conversacion:
        conversacion = repositorios.obtener_conversacion(conexion, conversacion_id)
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
        with servicios.conexion() as conexion:
            if entrada.conversacion_id is None:
                conversacion_id = repositorios.crear_conversacion(conexion)
                previos: list[MensajeConversacion] = []
            else:
                existente = repositorios.obtener_conversacion(conexion, entrada.conversacion_id)
                if existente is None:
                    raise HTTPException(404, "No existe esa conversación")
                conversacion_id, previos = existente.id, existente.mensajes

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
    previos: list[MensajeConversacion],
) -> Iterator[str]:
    """Corre el agente, reenvía sus eventos y al final guarda pregunta y respuesta."""
    yield _sse("conversacion", {"id": str(conversacion_id)})
    config = servicios.config
    pregunta_registrada = MensajeConversacion(rol="usuario", texto=pregunta, en=datetime.now(UTC))
    with servicios.conexion() as conexion:
        try:
            herramientas = HerramientasQA(conexion, servicios.embeddings)
            for evento in agente_qa.responder(
                pregunta,
                previos,
                servicios.cliente,
                herramientas,
                config.requerir("modelo_qa"),
                config.temperatura_qa,
                config.max_tokens_qa,
                config.max_rondas_qa,
            ):
                if isinstance(evento, agente_qa.EventoTexto):
                    yield _sse("texto", {"texto": evento.texto})
                elif isinstance(evento, agente_qa.EventoHerramienta):
                    yield _sse("herramienta", evento.herramienta.model_dump(mode="json"))
                else:
                    respuesta = MensajeConversacion(
                        rol="asistente",
                        texto=evento.texto,
                        herramientas=evento.herramientas,
                        en=datetime.now(UTC),
                    )
                    repositorios.agregar_mensajes(
                        conexion, conversacion_id, [pregunta_registrada, respuesta]
                    )
                    yield _sse(
                        "fin",
                        {
                            "texto": evento.texto,
                            "herramientas": [
                                h.model_dump(mode="json") for h in evento.herramientas
                            ],
                        },
                    )
        except Exception as error:  # el cliente ya recibió 200: el error viaja como evento
            log.exception("falló el chat")
            mensaje = (
                str(error) if isinstance(error, ErrorDelModelo) else "Error interno del servidor"
            )
            repositorios.agregar_mensajes(
                conexion,
                conversacion_id,
                [
                    pregunta_registrada,
                    MensajeConversacion(
                        rol="asistente", texto=f"[Error] {mensaje}", en=datetime.now(UTC)
                    ),
                ],
            )
            yield _sse("error", {"mensaje": mensaje})
