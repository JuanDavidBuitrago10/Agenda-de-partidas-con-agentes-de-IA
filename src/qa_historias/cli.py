"""CLI ``qa`` con Typer (sección 8).

La CLI es una capa delgada: lee la configuración, construye la fuente según el
modo y llama al pipeline. No contiene lógica de negocio, así que la misma
lógica servirá a la API (fase 5) y a los eventos de Workspace (fase 7).

Códigos de salida: 0 bien (también "sin cambios"), 1 error de datos o de
reunión, 2 modo no disponible.
"""

from enum import StrEnum
from typing import Annotated

import typer
from pydantic import ValidationError

from qa_historias import pipeline
from qa_historias.config import Configuracion
from qa_historias.ingesta import ModoNoDisponible, crear_fuente
from qa_historias.ingesta.base import IdDeReunionInvalido, ReunionNoEncontrada
from qa_historias.logs import configurar_logs
from qa_historias.preprocesamiento.linea_tiempo import LineaDeTiempoInvalida

app = typer.Typer(
    help="QA de historias de usuario desde Google Meet.",
    no_args_is_help=True,
    add_completion=False,
)


class ModoCli(StrEnum):
    simulado = "simulado"
    real = "real"


@app.callback()
def principal() -> None:
    """Se ejecuta antes de cualquier comando."""
    configurar_logs(Configuracion().nivel_log)


@app.command("ingest")
def ingest(
    reunion: Annotated[
        str, typer.Option("--reunion", help="ID de la reunión (sim-2611 o conferenceRecords/...).")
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
    except ModoNoDisponible as error:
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


@app.command("preprocesar")
def preprocesar(
    reunion: Annotated[str, typer.Option("--reunion", help="ID de la reunión ya ingerida.")],
) -> None:
    """Frames, visión y línea de tiempo (RF-04 a RF-06)."""
    config = Configuracion()
    try:
        resultado = pipeline.preprocesar(reunion, config.dir_datos, config.zona)
    except pipeline.PreprocesamientoNoDisponible as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=2) from error
    except (ReunionNoEncontrada, IdDeReunionInvalido, LineaDeTiempoInvalida) as error:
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
