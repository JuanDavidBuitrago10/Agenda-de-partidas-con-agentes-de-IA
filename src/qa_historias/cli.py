"""CLI ``qa`` con Typer (sección 8).

La CLI es una capa delgada: lee la configuración, construye la fuente según el
modo y llama al pipeline. No contiene lógica de negocio, así que la misma
lógica servirá a la API (fase 5) y a los eventos de Workspace (fase 7).

Códigos de salida: 0 bien (también "sin cambios"), 1 error de datos o de
reunión, 2 modo no disponible.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from typing import Annotated

import typer
from langchain_core.language_models import BaseChatModel
from pydantic import ValidationError

from qa_historias import pipeline
from qa_historias.agentes import qa as agente_qa
from qa_historias.agentes.cliente import ErrorDelModelo, NombreAgente, crear_modelo_chat
from qa_historias.agentes.estructurador import RespuestaNoJson
from qa_historias.agentes.herramientas_qa import conexion_compartida, crear_herramientas
from qa_historias.config import Configuracion, ConfiguracionIncompleta, activar_trazas
from qa_historias.dominio.validacion import SalidaInvalida
from qa_historias.ingesta import ModoNoDisponible, crear_fuente
from qa_historias.ingesta.base import IdDeReunionInvalido, ReunionNoEncontrada
from qa_historias.ingesta.web_videos import ErrorWebVideos, FuenteWebVideos, id_desde_nombre
from qa_historias.logs import configurar_logs
from qa_historias.persistencia.db import BaseNoDisponible, aplicar_migraciones, conectar
from qa_historias.persistencia.embeddings import (
    DimensionIncorrecta,
    EmbeddingsRemotos,
    ErrorDeEmbeddings,
    GeneradorEmbeddings,
    TextoDemasiadoLargo,
)
from qa_historias.persistencia.repositorios import Conexion
from qa_historias.preprocesamiento.audio import ErrorDeAudio, LimitesBloque
from qa_historias.preprocesamiento.linea_tiempo import LineaDeTiempoInvalida
from qa_historias.preprocesamiento.transcripcion import Transcriptor
from qa_historias.preprocesamiento.transcripcion_local import TranscriptorLocal

app = typer.Typer(
    help="QA de historias de usuario desde Google Meet.",
    no_args_is_help=True,
    add_completion=False,
)


class ModoCli(StrEnum):
    simulado = "simulado"
    real = "real"
    web_videos = "web-videos"


@app.callback()
def principal() -> None:
    """Se ejecuta antes de cualquier comando."""
    configurar_logs(Configuracion().nivel_log)
    activar_trazas()


@app.command("ingest")
def ingest(
    reunion: Annotated[
        str,
        typer.Option(
            "--reunion",
            help="ID de la reunión (sim-2611, conferenceRecords/... o el ID de qa videos).",
        ),
    ],
    modo: Annotated[
        ModoCli | None,
        typer.Option("--modo", help="De dónde sale la reunión. Por defecto, QA_MODO."),
    ] = None,
) -> None:
    """Paso de ingesta (RF-01 a RF-03): copia la reunión a datos/reuniones/<id>/."""
    config = Configuracion()
    modo_efectivo = modo.value if modo is not None else config.modo
    try:
        fuente = crear_fuente(modo_efectivo, config)
        resultado = pipeline.ingerir(fuente, reunion, config.dir_datos)
    except (ModoNoDisponible, ConfiguracionIncompleta, ErrorWebVideos) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (ReunionNoEncontrada, IdDeReunionInvalido) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except ValidationError as error:
        typer.echo(
            f"Error: los datos de la reunión no tienen el formato esperado.\n{error}", err=True
        )
        raise typer.Exit(code=1) from error

    for parte in resultado.reuniones:
        if parte.sin_cambios:
            typer.echo(
                f"Reunión {parte.reunion_id}: sin cambios, ya estaba ingerida en {parte.carpeta}."
            )
        else:
            typer.echo(
                f"Reunión {parte.reunion_id}: {len(parte.archivos_escritos)} archivo(s) "
                f"escrito(s) en {parte.carpeta}: {', '.join(parte.archivos_escritos)}"
            )
    for omitida in resultado.omitidas:
        typer.echo(f"Reunión {omitida.reunion_id}: omitida, {omitida.motivo}.")
    if resultado.entradas_fuera_de_grabacion:
        typer.echo(
            f"Aviso: {resultado.entradas_fuera_de_grabacion} entrada(s) del transcript "
            "quedaron fuera de toda grabación y no se ingirieron."
        )
    if not resultado.reuniones:
        typer.echo(f"La llamada {resultado.id_llamada} no tiene grabaciones listas.")


@app.command("videos")
def videos() -> None:
    """Lista los videos del servicio web-videos con el ID de reunión de cada uno."""
    config = Configuracion()
    try:
        fuente = crear_fuente("web-videos", config)
        assert isinstance(fuente, FuenteWebVideos)
        lista = fuente.listar()
    except (ConfiguracionIncompleta, ErrorWebVideos) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    if not lista:
        typer.echo("El servicio no tiene videos.")
    for video in sorted(lista, key=lambda v: v.modificado):
        typer.echo(
            f"{id_desde_nombre(video.nombre)}\t{video.nombre}\t"
            f"{video.tamano_bytes / 1e6:.1f} MB\tsubido {video.modificado:%Y-%m-%d %H:%M}"
        )


def crear_transcriptor(config: Configuracion) -> Transcriptor | None:
    """Único punto donde se construye el transcriptor real. Las pruebas lo reemplazan.

    Devuelve ``None`` si no hay modelo configurado: la mayoría de reuniones
    traen transcript de Meet y no lo necesitan. El pipeline avisa solo si una
    reunión sí hace falta transcribirla. Construirlo es barato: el modelo se
    carga la primera vez que se transcribe.
    """
    if config.modelo_transcripcion is None:
        return None
    # Hoy QA_TRANSCRIPTOR solo admite "local"; el día que exista la API, aquí
    # se elige la clase según su valor.
    return TranscriptorLocal(
        config.modelo_transcripcion,
        config.idioma_transcripcion,
        config.dispositivo_transcripcion,
    )


def limites_bloque(config: Configuracion) -> LimitesBloque:
    return LimitesBloque(
        max_segundos=config.max_segundos_bloque,
        max_bytes=config.max_mb_bloque * 1024 * 1024,
        solape_segundos=config.solape_segundos_bloque,
    )


@app.command("preprocesar")
def preprocesar(
    reunion: Annotated[str, typer.Option("--reunion", help="ID de la reunión ya ingerida.")],
) -> None:
    """Línea de tiempo: voz (transcript de Meet o audio del video) y pantalla (RF-04 a RF-06)."""
    config = Configuracion()
    try:
        resultado = pipeline.preprocesar(
            reunion,
            config.dir_datos,
            config.zona,
            transcriptor=crear_transcriptor(config),
            limites=limites_bloque(config),
        )
    except pipeline.PreprocesamientoNoDisponible as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (
        ReunionNoEncontrada,
        IdDeReunionInvalido,
        LineaDeTiempoInvalida,
        ErrorDeAudio,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except ValidationError as error:
        typer.echo(f"Error: los datos ingeridos no tienen el formato esperado.\n{error}", err=True)
        raise typer.Exit(code=1) from error

    estado = "sin cambios" if resultado.sin_cambios else "guardada"
    typer.echo(
        f"Línea de tiempo de {resultado.reunion_id} {estado}: {resultado.eventos} eventos "
        f"({resultado.eventos_voz} de voz, {resultado.eventos_pantalla} de pantalla) "
        f"en {resultado.ruta}"
    )

    # RF-06: la línea de tiempo también va a la tabla eventos, antes del agente.
    if config.database_url:
        with _abrir_base(config) as conexion:
            pipeline.registrar_eventos(resultado.reunion_id, config.dir_datos, conexion)
        typer.echo(f"Eventos de {resultado.reunion_id} guardados en la base.")
    else:
        typer.echo(
            "Aviso: QA_DATABASE_URL no está configurada; los eventos no se guardaron en la base."
        )


def crear_modelo(config: Configuracion, agente: NombreAgente) -> BaseChatModel:
    """Único punto donde la CLI construye un modelo real. Las pruebas lo reemplazan."""
    return crear_modelo_chat(config, agente)


@app.command("estructurar")
def estructurar(
    reunion: Annotated[str, typer.Option("--reunion", help="ID de la reunión preprocesada.")],
) -> None:
    """Llama al agente y valida; imprime el resultado y lo deja en disco (no en la base)."""
    config = Configuracion()
    try:
        modelo = crear_modelo(config, "estructurador")
        resultado = pipeline.estructurar(
            reunion,
            config.dir_datos,
            modelo,
            config.max_intentos_estructurador,
            config.max_reintentos_llm,
        )
    except ConfiguracionIncompleta as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (
        ReunionNoEncontrada,
        IdDeReunionInvalido,
        RespuestaNoJson,
        SalidaInvalida,
        ErrorDelModelo,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error

    typer.echo(resultado.model_dump_json(indent=2))

    # Resumen legible por stderr, para no ensuciar el JSON de stdout.
    validacion = resultado.validacion
    for valido in validacion.validos:
        r = valido.registro
        tramos = ", ".join(f"{s.inicio}-{s.fin}" for s in r.segmentos)
        marca = "  [revisión]" if valido.revision else ""
        typer.echo(f"{r.historia_id}: {r.titulo} ({tramos}){marca}", err=True)
    for tramo in validacion.sin_asignar:
        typer.echo(f"Sin asignar {tramo.inicio}-{tramo.fin}: {tramo.motivo}", err=True)
    for rechazo in validacion.rechazados:
        typer.echo(
            f"RECHAZADO {rechazo.seccion}[{rechazo.indice}] {rechazo.historia_id or ''}: "
            + "; ".join(rechazo.motivos),
            err=True,
        )
    tokens = sum(c.tokens_entrada + c.tokens_salida for c in resultado.consumo)
    typer.echo(f"Intentos: {resultado.intentos}. Tokens: {tokens}.", err=True)


# --- Base de datos (fase 4) --------------------------------------------------------------


@contextmanager
def _abrir_base(config: Configuracion) -> Iterator[Conexion]:
    """Conecta, aplica migraciones pendientes y cierra al terminar."""
    try:
        conexion = conectar(config.requerir("database_url"))
    except (ConfiguracionIncompleta, BaseNoDisponible) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    try:
        aplicar_migraciones(conexion)
        yield conexion
    finally:
        conexion.close()


def crear_embeddings(config: Configuracion) -> GeneradorEmbeddings:
    """Único punto donde se construye el generador real. Las pruebas lo reemplazan."""
    return EmbeddingsRemotos.desde_configuracion(config)


@app.command("migrar")
def migrar() -> None:
    """Aplica las migraciones pendientes de la base."""
    config = Configuracion()
    with _abrir_base(config):
        pass  # _abrir_base ya aplicó las migraciones
    typer.echo("Base de datos al día.")


@app.command("guardar")
def guardar(
    reunion: Annotated[str, typer.Option("--reunion", help="ID de la reunión estructurada.")],
) -> None:
    """Persiste registros, eventos y fragmentos con embeddings (RF-09)."""
    config = Configuracion()
    try:
        # Primero la base: sin ella no hay dónde guardar, y es el error más útil.
        with _abrir_base(config) as conexion:
            embeddings = crear_embeddings(config)
            resumen = pipeline.guardar(reunion, config.dir_datos, conexion, embeddings)
    except ConfiguracionIncompleta as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (ReunionNoEncontrada, IdDeReunionInvalido, DimensionIncorrecta) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error

    typer.echo(
        f"Reunión {resumen.reunion_id} guardada: {resumen.registros} registro(s) "
        f"({resumen.en_revision} para revisión), {resumen.eventos} eventos, "
        f"{resumen.fragmentos} fragmentos."
    )


@app.command("run")
def run(
    reunion: Annotated[str, typer.Option("--reunion", help="ID de la llamada.")],
    modo: Annotated[
        ModoCli | None,
        typer.Option("--modo", help="De dónde sale la reunión. Por defecto, QA_MODO."),
    ] = None,
) -> None:
    """Pipeline completo: ingesta → preprocesamiento → estructurador → base.

    El orden está fijo aquí (no hay agente orquestador). Se procesa cada
    grabación de la llamada como una reunión.
    """
    config = Configuracion()
    try:
        fuente = crear_fuente(modo.value if modo is not None else config.modo, config)
        modelo = crear_modelo(config, "estructurador")
        embeddings = crear_embeddings(config)
        transcriptor = crear_transcriptor(config)
        with _abrir_base(config) as conexion:
            llamada = pipeline.ingerir(fuente, reunion, config.dir_datos)
            if not llamada.reuniones:
                typer.echo(f"La llamada {llamada.id_llamada} no tiene grabaciones listas.")
            for parte in llamada.reuniones:
                rid = parte.reunion_id
                linea = pipeline.preprocesar(
                    rid,
                    config.dir_datos,
                    config.zona,
                    transcriptor=transcriptor,
                    limites=limites_bloque(config),
                )
                pipeline.registrar_eventos(rid, config.dir_datos, conexion)
                estructura = pipeline.estructurar(
                    rid,
                    config.dir_datos,
                    modelo,
                    config.max_intentos_estructurador,
                    config.max_reintentos_llm,
                )
                resumen = pipeline.guardar(rid, config.dir_datos, conexion, embeddings)
                typer.echo(
                    f"Reunión {rid}: {linea.eventos} eventos, "
                    f"{resumen.registros} historia(s) guardada(s) "
                    f"({resumen.en_revision} para revisión), "
                    f"{len(estructura.validacion.rechazados)} rechazada(s), "
                    f"{resumen.fragmentos} fragmentos."
                )
    except (ModoNoDisponible, ConfiguracionIncompleta, ErrorWebVideos) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (
        ReunionNoEncontrada,
        IdDeReunionInvalido,
        RespuestaNoJson,
        SalidaInvalida,
        ErrorDelModelo,
        DimensionIncorrecta,
        TextoDemasiadoLargo,
        ErrorDeEmbeddings,
        pipeline.PreprocesamientoNoDisponible,
        LineaDeTiempoInvalida,
        ErrorDeAudio,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error


# --- Agente de QA, API y web (fase 5) -------------------------------------------------------


@app.command("ask")
def ask(
    pregunta: Annotated[str, typer.Argument(help="Pregunta para el agente de QA.")],
) -> None:
    """Pregunta al agente de QA desde la terminal. No guarda la conversación."""
    config = Configuracion()
    try:
        modelo = crear_modelo(config, "qa")
        embeddings = crear_embeddings(config)
        with _abrir_base(config) as conexion:
            fabrica = conexion_compartida(conexion)

            agente = agente_qa.construir_agente(
                modelo,
                crear_herramientas(fabrica, embeddings),
                fabrica,
                embeddings.modelo,
                config.max_rondas_qa,
                config.max_reintentos_llm,
            )
            for evento in agente_qa.responder(pregunta, [], agente):
                if isinstance(evento, agente_qa.EventoTexto):
                    typer.echo(evento.texto, nl=False)
                elif isinstance(evento, agente_qa.EventoHerramienta):
                    h = evento.herramienta
                    detalle = f"error: {h.error}" if h.error else f"{h.resultados} resultado(s)"
                    typer.echo(f"\n[herramienta] {h.nombre} {h.argumentos} -> {detalle}", err=True)
            typer.echo("")
    except ConfiguracionIncompleta as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (ErrorDelModelo, ErrorDeEmbeddings) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error


@app.command("serve")
def serve() -> None:
    """Levanta la API y la web de QA (QA_HOST:QA_PUERTO)."""
    import uvicorn

    from qa_historias.api import crear_app

    config = Configuracion()
    try:
        config.requerir("database_url")
    except ConfiguracionIncompleta as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    typer.echo(f"Web de QA en http://{config.host}:{config.puerto}  (API en /docs)")
    uvicorn.run(crear_app(), host=config.host, port=config.puerto, log_level="warning")
