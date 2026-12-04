"""CLI ``qa`` con Typer (sección 8).

La CLI es una capa delgada: lee la configuración, construye la fuente según el
modo y llama al pipeline. No contiene lógica de negocio, así que la misma
lógica servirá a la API (fase 5) y a los eventos de Workspace (fase 7).

Códigos de salida: 0 bien (también "sin cambios"), 1 error de datos o de
reunión, 2 modo no disponible.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Annotated

import typer
from langchain_core.language_models import BaseChatModel
from pydantic import ValidationError

from qa_stories import pipeline
from qa_stories.agents import qa as qa_agent
from qa_stories.agents.client import AgentName, ModelError, create_chat_model
from qa_stories.agents.qa_tools import create_tools, shared_connection
from qa_stories.agents.structurer import NonJsonResponse
from qa_stories.config import MissingSetting, Settings, enable_tracing
from qa_stories.domain.models import KnownStory
from qa_stories.domain.validation import InvalidOutput
from qa_stories.ingestion import ModeUnavailable, create_source
from qa_stories.ingestion.base import InvalidMeetingId, MeetingNotFound, MeetingSource
from qa_stories.ingestion.web_videos import WebVideosError, WebVideosSource
from qa_stories.logs import command_log_file, configure_logging
from qa_stories.persistence import repositories
from qa_stories.persistence.db import DatabaseUnavailable, apply_migrations, connect
from qa_stories.persistence.embeddings import (
    EmbeddingGenerator,
    EmbeddingsError,
    RemoteEmbeddings,
    TextTooLong,
    WrongDimension,
)
from qa_stories.persistence.repositories import DbConnection
from qa_stories.preprocessing.api_transcription import ApiTranscriber, TranscriptionError
from qa_stories.preprocessing.audio import AudioError, BlockLimits
from qa_stories.preprocessing.frames import FrameExtractor
from qa_stories.preprocessing.local_transcription import LocalTranscriber
from qa_stories.preprocessing.screen_ocr import OcrDescriber, SceneChangeExtractor
from qa_stories.preprocessing.speakers import NameReader, OcrModel, RapidOcrReader
from qa_stories.preprocessing.timeline import InvalidTimeline
from qa_stories.preprocessing.transcription import Transcriber
from qa_stories.preprocessing.vision import FrameDescriber

app = typer.Typer(
    help="QA de historias de usuario desde Google Meet.",
    no_args_is_help=True,
    add_completion=False,
)


class CliMode(StrEnum):
    simulado = "simulado"
    real = "real"
    web_videos = "web-videos"


@app.callback()
def main_callback(ctx: typer.Context) -> None:
    """Se ejecuta antes de cualquier comando."""
    config = Settings()
    command = ctx.invoked_subcommand
    log_file = command_log_file(config.log_file, command) if config.log_file and command else None
    configure_logging(config.log_level, log_file, config.log_days)
    enable_tracing()


@app.command("ingest")
def ingest(
    meeting: Annotated[
        str,
        typer.Option(
            "--reunion",
            help="ID de la reunión (sim-2611, conferenceRecords/...). En web-videos, el nombre del "
            "video o su ID vid-... (ver qa videos).",
        ),
    ],
    mode: Annotated[
        CliMode | None,
        typer.Option("--modo", help="De dónde sale la reunión. Por defecto, QA_MODO."),
    ] = None,
) -> None:
    """Paso de ingesta (RF-01 a RF-03): copia la reunión a data/meetings/<id>/."""
    config = Settings()
    effective_mode = mode.value if mode is not None else config.mode
    try:
        source = create_source(effective_mode, config)
        meeting = _resolve_video(source, meeting)
        result = pipeline.ingest(source, meeting, config.data_dir)
    except (ModeUnavailable, MissingSetting, WebVideosError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (MeetingNotFound, InvalidMeetingId) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except ValidationError as error:
        typer.echo(
            f"Error: los datos de la reunión no tienen el formato esperado.\n{error}", err=True
        )
        raise typer.Exit(code=1) from error

    for part in result.meetings:
        if part.unchanged:
            typer.echo(
                f"Reunión {part.meeting_id}: sin cambios, ya estaba ingerida en {part.folder}."
            )
        else:
            typer.echo(
                f"Reunión {part.meeting_id}: {len(part.files_written)} archivo(s) "
                f"escrito(s) en {part.folder}: {', '.join(part.files_written)}"
            )
    for skipped_item in result.skipped:
        typer.echo(f"Reunión {skipped_item.meeting_id}: omitida, {skipped_item.reason}.")
    if result.entries_outside_recordings:
        typer.echo(
            f"Aviso: {result.entries_outside_recordings} entrada(s) del transcript "
            "quedaron fuera de toda grabación y no se ingirieron."
        )
    if not result.meetings:
        typer.echo(f"La llamada {result.call_id} no tiene grabaciones listas.")


def _resolve_video(source: MeetingSource, reference: str) -> str:
    """In web-videos mode, turns a video name into its meeting ID (vid-...)."""
    if not isinstance(source, WebVideosSource):
        return reference
    meeting_id = source.resolve(reference)
    if meeting_id != reference:
        typer.echo(f"Video {reference!r} → reunión {meeting_id}")
    return meeting_id


@app.command("videos")
def videos() -> None:
    """Lista los videos del servicio web-videos con su ID de reunión, si ya se descargaron."""
    config = Settings()
    try:
        source = create_source("web-videos", config)
        assert isinstance(source, WebVideosSource)
        items = source.list_videos()
    except (MissingSetting, WebVideosError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    if not items:
        typer.echo("El servicio no tiene videos.")
    for video in sorted(items, key=lambda v: v.modified):
        typer.echo(
            f"{source.known_id(video) or '(sin ingerir)'}\t{video.name}\t"
            f"{video.size_bytes / 1e6:.1f} MB\tsubido {video.modified:%Y-%m-%d %H:%M}"
        )


def create_transcriber(config: Settings) -> Transcriber | None:
    """Único punto donde se construye el transcriptor real. Las pruebas lo reemplazan.

    Devuelve ``None`` si no hay modelo configurado: la mayoría de reuniones
    traen transcript de Meet y no lo necesitan. El pipeline avisa solo si una
    reunión sí hace falta transcribirla. Construirlo es barato: el modelo se
    carga la primera vez que se transcribe.
    """
    if config.transcription_model is None:
        return None
    if config.transcriber == "api":
        models = [config.transcription_model]
        if config.transcription_fallback_model:
            models.append(config.transcription_fallback_model)
        return ApiTranscriber(
            models,
            config.transcription_language,
            config.openrouter_url,
            lambda: config.require("openrouter_api_key"),
            max_retries=config.max_llm_retries,
        )
    return LocalTranscriber(
        config.transcription_model,
        config.transcription_language,
        config.transcription_device,
        window_s=config.whisper_window_s,
    )


def create_screen_reader(config: Settings) -> tuple[FrameExtractor | None, FrameDescriber | None]:
    """Only place that builds the real screen OCR. Tests replace it."""
    if not config.read_screens:
        return None, None
    return SceneChangeExtractor(), OcrDescriber(ocr_model(config))


def create_speaker_reader(config: Settings) -> NameReader | None:
    """Only place that builds the real OCR reader. Tests replace it."""
    return RapidOcrReader(ocr_model(config)) if config.detect_speakers else None


def ocr_model(config: Settings) -> OcrModel:
    model = OcrModel(
        recognizer=Path(config.require("ocr_model")),
        dictionary=Path(config.require("ocr_dictionary")),
    )
    model.check()
    return model


def block_limits(config: Settings) -> BlockLimits:
    return BlockLimits(
        max_seconds=config.block_max_seconds,
        max_bytes=config.block_max_mb * 1024 * 1024,
        overlap_seconds=config.block_overlap_seconds,
    )


@app.command("preprocesar")
def preprocess(
    meeting: Annotated[str, typer.Option("--reunion", help="ID de la reunión ya ingerida.")],
    force: Annotated[
        bool,
        typer.Option(
            "--forzar",
            help="Empieza de cero: vuelve a transcribir y a leer hablantes y pantallas "
            "aunque ya estén guardados (por ejemplo, tras cambiar el modelo OCR).",
        ),
    ] = False,
) -> None:
    """Línea de tiempo: voz (transcript de Meet o audio del video) y pantalla (RF-04 a RF-06)."""
    config = Settings()
    try:
        result = pipeline.preprocess(
            meeting,
            config.data_dir,
            config.tz,
            transcriber=create_transcriber(config),
            limits=block_limits(config),
            speaker_reader=create_speaker_reader(config),
            extractor=create_screen_reader(config)[0],
            describer=create_screen_reader(config)[1],
            force=force,
        )
    except (pipeline.PreprocessingUnavailable, MissingSetting) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (
        MeetingNotFound,
        InvalidMeetingId,
        InvalidTimeline,
        AudioError,
        TranscriptionError,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except ValidationError as error:
        typer.echo(f"Error: los datos ingeridos no tienen el formato esperado.\n{error}", err=True)
        raise typer.Exit(code=1) from error

    state = "sin cambios" if result.unchanged else "guardada"
    typer.echo(
        f"Línea de tiempo de {result.meeting_id} {state}: {result.events} eventos "
        f"({result.voice_events} de voz, {result.screen_events} de pantalla) "
        f"en {result.path}"
    )

    # RF-06: la línea de tiempo también va a la tabla eventos, antes del agente.
    if config.database_url:
        with _open_db(config) as connection:
            pipeline.register_events(result.meeting_id, config.data_dir, connection)
        typer.echo(f"Eventos de {result.meeting_id} guardados en la base.")
    else:
        typer.echo(
            "Aviso: QA_DATABASE_URL no está configurada; los eventos no se guardaron en la base."
        )


def create_model(config: Settings, agent: AgentName) -> BaseChatModel:
    """Único punto donde la CLI construye un modelo real. Las pruebas lo reemplazan."""
    return create_chat_model(config, agent)


def _catalog(connection: DbConnection) -> list[KnownStory]:
    return [KnownStory(story_id=s.id, title=s.title) for s in repositories.list_stories(connection)]


def _known_stories(config: Settings) -> list[KnownStory]:
    """Stories already registered, so the structurer can match them by topic.

    Optional: without a database the catalog is empty and structuring goes on.
    """
    if not config.database_url:
        return []
    try:
        connection = connect(config.database_url)
    except DatabaseUnavailable as error:
        typer.echo(f"Aviso: sin catálogo de historias ({error}).", err=True)
        return []
    try:
        apply_migrations(connection)
        return _catalog(connection)
    finally:
        connection.close()


@app.command("estructurar")
def structure(
    meeting: Annotated[str, typer.Option("--reunion", help="ID de la reunión preprocesada.")],
) -> None:
    """Llama al agente y valida; imprime el resultado y lo deja en disco (no en la base)."""
    config = Settings()
    try:
        model = create_model(config, "structurer")
        result = pipeline.structure(
            meeting,
            config.data_dir,
            model,
            config.structurer_max_attempts,
            config.max_llm_retries,
            known_stories=_known_stories(config),
        )
    except MissingSetting as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (
        MeetingNotFound,
        InvalidMeetingId,
        NonJsonResponse,
        InvalidOutput,
        ModelError,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error

    typer.echo(result.model_dump_json(indent=2))

    # Resumen legible por stderr, para no ensuciar el JSON de stdout.
    validation = result.validation
    for valid_item in validation.valid:
        r = valid_item.record
        spans = ", ".join(f"{s.start}-{s.end}" for s in r.segments)
        mark = "  [revisión]" if valid_item.needs_review else ""
        typer.echo(f"{r.story_id}: {r.title} ({spans}){mark}", err=True)
    for span in validation.unassigned:
        typer.echo(f"Sin asignar {span.start}-{span.end}: {span.reason}", err=True)
    for rejection in validation.rejected:
        typer.echo(
            f"RECHAZADO {rejection.section}[{rejection.index}] {rejection.story_id or ''}: "
            + "; ".join(rejection.reasons),
            err=True,
        )
    tokens = sum(c.input_tokens + c.output_tokens for c in result.usage)
    typer.echo(f"Intentos: {result.attempts}. Tokens: {tokens}.", err=True)


# --- Base de datos (fase 4) --------------------------------------------------------------


@contextmanager
def _open_db(config: Settings) -> Iterator[DbConnection]:
    """Conecta, aplica migraciones pendientes y cierra al terminar."""
    try:
        connection = connect(config.require("database_url"))
    except (MissingSetting, DatabaseUnavailable) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    try:
        apply_migrations(connection)
        yield connection
    finally:
        connection.close()


def create_embeddings(config: Settings) -> EmbeddingGenerator:
    """Único punto donde se construye el generador real. Las pruebas lo reemplazan."""
    return RemoteEmbeddings.from_config(config)


@app.command("migrar")
def migrate() -> None:
    """Aplica las migraciones pendientes de la base."""
    config = Settings()
    with _open_db(config):
        pass  # _abrir_base ya aplicó las migraciones
    typer.echo("Base de datos al día.")


@app.command("guardar")
def save(
    meeting: Annotated[str, typer.Option("--reunion", help="ID de la reunión estructurada.")],
) -> None:
    """Persiste registros, eventos y fragmentos con embeddings (RF-09)."""
    config = Settings()
    try:
        # Primero la base: sin ella no hay dónde guardar, y es el error más útil.
        with _open_db(config) as connection:
            embeddings = create_embeddings(config)
            summary = pipeline.save(meeting, config.data_dir, connection, embeddings)
    except MissingSetting as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (MeetingNotFound, InvalidMeetingId, WrongDimension) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error

    typer.echo(
        f"Reunión {summary.meeting_id} guardada: {summary.records} registro(s) "
        f"({summary.in_review} para revisión), {summary.events} eventos, "
        f"{summary.chunks} fragmentos."
    )


@app.command("run")
def run(
    meeting: Annotated[str, typer.Option("--reunion", help="ID de la llamada.")],
    mode: Annotated[
        CliMode | None,
        typer.Option("--modo", help="De dónde sale la reunión. Por defecto, QA_MODO."),
    ] = None,
) -> None:
    """Pipeline completo: ingesta → preprocesamiento → estructurador → base.

    El orden está fijo aquí (no hay agente orquestador). Se procesa cada
    grabación de la llamada como una reunión.
    """
    config = Settings()
    try:
        source = create_source(mode.value if mode is not None else config.mode, config)
        meeting = _resolve_video(source, meeting)
        model = create_model(config, "structurer")
        embeddings = create_embeddings(config)
        transcriber = create_transcriber(config)
        with _open_db(config) as connection:
            call = pipeline.ingest(source, meeting, config.data_dir)
            if not call.meetings:
                typer.echo(f"La llamada {call.call_id} no tiene grabaciones listas.")
            for part in call.meetings:
                mid = part.meeting_id
                preprocessed = pipeline.preprocess(
                    mid,
                    config.data_dir,
                    config.tz,
                    transcriber=transcriber,
                    limits=block_limits(config),
                    speaker_reader=create_speaker_reader(config),
                    extractor=create_screen_reader(config)[0],
                    describer=create_screen_reader(config)[1],
                )
                pipeline.register_events(mid, config.data_dir, connection)
                structuring = pipeline.structure(
                    mid,
                    config.data_dir,
                    model,
                    config.structurer_max_attempts,
                    config.max_llm_retries,
                    known_stories=_catalog(connection),
                )
                summary = pipeline.save(mid, config.data_dir, connection, embeddings)
                typer.echo(
                    f"Reunión {mid}: {preprocessed.events} eventos, "
                    f"{summary.records} historia(s) guardada(s) "
                    f"({summary.in_review} para revisión), "
                    f"{len(structuring.validation.rejected)} rechazada(s), "
                    f"{summary.chunks} fragmentos."
                )
    except (ModeUnavailable, MissingSetting, WebVideosError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (
        MeetingNotFound,
        InvalidMeetingId,
        NonJsonResponse,
        InvalidOutput,
        ModelError,
        WrongDimension,
        TextTooLong,
        EmbeddingsError,
        pipeline.PreprocessingUnavailable,
        InvalidTimeline,
        AudioError,
        TranscriptionError,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error


# --- Agente de QA, API y web (fase 5) -------------------------------------------------------


@app.command("ask")
def ask(
    question: Annotated[
        str, typer.Argument(help="Pregunta para el agente de QA.", metavar="PREGUNTA")
    ],
) -> None:
    """Pregunta al agente de QA desde la terminal. No guarda la conversación."""
    config = Settings()
    try:
        model = create_model(config, "qa")
        embeddings = create_embeddings(config)
        with _open_db(config) as connection:
            factory = shared_connection(connection)

            agent = qa_agent.build_agent(
                model,
                create_tools(factory, embeddings),
                factory,
                embeddings.model,
                config.qa_max_rounds,
                config.max_llm_retries,
            )
            for event in qa_agent.respond(question, [], agent):
                if isinstance(event, qa_agent.TextEvent):
                    typer.echo(event.text, nl=False)
                elif isinstance(event, qa_agent.ToolEvent):
                    h = event.tool_use
                    detail = f"error: {h.error}" if h.error else f"{h.results} resultado(s)"
                    typer.echo(f"\n[herramienta] {h.name} {h.arguments} -> {detail}", err=True)
            typer.echo("")
    except MissingSetting as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (ModelError, EmbeddingsError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error


@app.command("serve")
def serve() -> None:
    """Levanta la API y la web de QA (QA_HOST:QA_PUERTO)."""
    import uvicorn

    from qa_stories.api import create_app

    config = Settings()
    try:
        config.require("database_url")
    except MissingSetting as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    typer.echo(f"Web de QA en http://{config.host}:{config.port}  (API en /docs)")
    server_config = uvicorn.Config(
        create_app(), host=config.host, port=config.port, log_level="warning"
    )
    # Unhandled request errors are logged by uvicorn.error, not by qa_stories. uvicorn
    # resets its loggers when building the Config, so the file handler goes in after.
    file_handler = next(
        (
            h
            for h in logging.getLogger("qa_stories").handlers
            if isinstance(h, TimedRotatingFileHandler)
        ),
        None,
    )
    if file_handler is not None:
        logging.getLogger("uvicorn.error").addHandler(file_handler)
    uvicorn.Server(server_config).run()
