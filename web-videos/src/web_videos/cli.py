"""Comando `videos`: generar la llave y arrancar el servidor."""

import logging
import secrets
import shutil
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from web_videos.app import crear_app
from web_videos.config import Configuracion, ErrorConfiguracion

app = typer.Typer(help="Servicio para subir y descargar videos mp4.", no_args_is_help=True)

VARIABLE_LLAVE = "VIDEOS_API_KEY"


@app.command()
def serve(
    host: Annotated[str | None, typer.Option(help="Por defecto, VIDEOS_HOST.")] = None,
    puerto: Annotated[int | None, typer.Option(help="Por defecto, VIDEOS_PUERTO.")] = None,
) -> None:
    """Arranca la web y la API."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = Configuracion()
    try:
        aplicacion = crear_app(config)
    except ErrorConfiguracion as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    uvicorn.run(aplicacion, host=host or config.host, port=puerto or config.puerto)


@app.command("generar-llave")
def generar_llave(
    archivo: Annotated[Path, typer.Option(help="Archivo .env donde guardarla.")] = Path(".env"),
    forzar: Annotated[bool, typer.Option(help="Reemplazar una llave existente.")] = False,
) -> None:
    """Genera una llave aleatoria y la guarda en .env (lo crea desde .env.example si falta)."""
    if not archivo.exists():
        ejemplo = archivo.with_name(".env.example")
        if ejemplo.exists():
            shutil.copyfile(ejemplo, archivo)
        else:
            archivo.write_text("", encoding="utf-8")

    lineas = archivo.read_text(encoding="utf-8").splitlines()
    actual = next((ln for ln in lineas if ln.startswith(f"{VARIABLE_LLAVE}=")), None)
    if actual is not None and actual.split("=", 1)[1].strip() and not forzar:
        typer.echo(f"{archivo} ya tiene una llave. Usa --forzar para reemplazarla.", err=True)
        raise typer.Exit(1)

    # 32 bytes aleatorios = 256 bits: imposible de adivinar por fuerza bruta.
    llave = secrets.token_urlsafe(32)
    nueva = f"{VARIABLE_LLAVE}={llave}"
    if actual is None:
        lineas.append(nueva)
    else:
        lineas = [nueva if ln == actual else ln for ln in lineas]
    archivo.write_text("\n".join(lineas) + "\n", encoding="utf-8")

    typer.echo(f"Llave guardada en {archivo}. Compártela con el cliente por un canal seguro:")
    typer.echo(llave)
