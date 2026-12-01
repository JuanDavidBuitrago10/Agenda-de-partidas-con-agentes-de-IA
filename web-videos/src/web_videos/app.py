"""API HTTP y web de subida.

Rutas (todas las de /api exigen la cabecera X-API-Key):
    GET  /api/videos                  nombres de los videos
    GET  /api/videos/descargar-todo   todos los videos en un ZIP
    POST /api/videos/descargar        {"nombres": [...]}  los elegidos en un ZIP
    POST /api/videos/descargar-uno    {"nombre": "..."}   un video
    POST /api/videos/eliminar         {"nombre": "..."}   eliminar un video
    PUT  /api/videos/{nombre}         subir un video (cuerpo = bytes del mp4)
    GET  /                            web para subir

Los nombres viajan en un cuerpo JSON y no en la URL: así no hay que codificar espacios
ni tildes, y no quedan registrados en los logs de acceso de ngrok ni de uvicorn.
La subida es la excepción: su cuerpo es el mp4 mismo (hasta 2 GB), y meterlo en un JSON
obligaría a codificarlo en base64 y a tenerlo entero en memoria.
"""

import logging
import secrets
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from web_videos.almacen import (
    Almacen,
    ErrorAlmacen,
    InfoVideo,
    NoEsMp4,
    NombreInvalido,
    VideoDuplicado,
    VideoEnUso,
    VideoMuyGrande,
    VideoNoEncontrado,
)
from web_videos.config import Configuracion

log = logging.getLogger(__name__)

DIR_ESTATICO = Path(__file__).parent / "estatico"
MAX_NOMBRES_POR_SOLICITUD = 1000

_CODIGOS: dict[type[ErrorAlmacen], int] = {
    NombreInvalido: status.HTTP_400_BAD_REQUEST,
    VideoNoEncontrado: status.HTTP_404_NOT_FOUND,
    VideoDuplicado: status.HTTP_409_CONFLICT,
    VideoEnUso: status.HTTP_409_CONFLICT,
    VideoMuyGrande: status.HTTP_413_CONTENT_TOO_LARGE,
    NoEsMp4: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
}

_cabecera_llave = APIKeyHeader(name="X-API-Key", auto_error=False)


class SolicitudVideo(BaseModel):
    """Cuerpo para operar sobre un solo video."""

    # forbid: un campo mal escrito (p. ej. "name") da 422 en vez de ignorarse en silencio.
    model_config = ConfigDict(extra="forbid")

    nombre: str = Field(examples=["clase 1.mp4"])


class SolicitudVideos(BaseModel):
    """Cuerpo para descargar varios videos en un ZIP."""

    model_config = ConfigDict(extra="forbid")

    nombres: list[str] = Field(
        min_length=1, max_length=MAX_NOMBRES_POR_SOLICITUD, examples=[["a.mp4", "b.mp4"]]
    )


def _respuesta_zip(almacen: Almacen, nombres: list[str]) -> StreamingResponse:
    partes = almacen.zip_en_flujo(nombres)
    log.info("Descarga ZIP de %d video(s)", len(set(nombres)))
    return StreamingResponse(
        partes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="videos.zip"'},
    )


def crear_app(config: Configuracion | None = None) -> FastAPI:
    config = config or Configuracion()
    # Falla al arrancar, no en la primera petición, si no hay llave.
    llave = config.requerir_llave().encode()
    almacen = Almacen(config.dir_almacen, config.max_bytes)

    def verificar_llave(recibida: Annotated[str | None, Depends(_cabecera_llave)]) -> None:
        # compare_digest tarda lo mismo acierte o no: no deja adivinar la llave por tiempos.
        if recibida is None or not secrets.compare_digest(recibida.encode(), llave):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Llave inválida o ausente.")

    app = FastAPI(title="Web de videos", version="0.2.0")
    api = APIRouter(prefix="/api", dependencies=[Depends(verificar_llave)], tags=["videos"])

    @app.exception_handler(ErrorAlmacen)
    async def error_almacen(_: Request, error: ErrorAlmacen) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=_CODIGOS[type(error)])

    @api.get("/videos", response_model=list[InfoVideo])
    def listar() -> list[InfoVideo]:
        return almacen.listar()

    @api.get("/videos/descargar-todo", response_class=StreamingResponse)
    def descargar_todo() -> StreamingResponse:
        nombres = [video.nombre for video in almacen.listar()]
        if not nombres:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No hay videos para descargar.")
        return _respuesta_zip(almacen, nombres)

    @api.post("/videos/descargar", response_class=StreamingResponse)
    def descargar_varios(solicitud: SolicitudVideos) -> StreamingResponse:
        return _respuesta_zip(almacen, solicitud.nombres)

    @api.post("/videos/descargar-uno", response_class=FileResponse)
    def descargar_uno(solicitud: SolicitudVideo) -> FileResponse:
        ruta = almacen.ruta(solicitud.nombre)
        log.info("Descarga de %s", ruta.name)
        return FileResponse(ruta, media_type="video/mp4", filename=ruta.name)

    @api.post("/videos/eliminar", status_code=status.HTTP_204_NO_CONTENT)
    def eliminar(solicitud: SolicitudVideo) -> None:
        almacen.eliminar(solicitud.nombre)

    @api.put("/videos/{nombre}", response_model=InfoVideo, status_code=status.HTTP_201_CREATED)
    async def subir(nombre: str, request: Request) -> InfoVideo:
        largo = request.headers.get("content-length")
        if largo is not None and largo.isdigit() and int(largo) > almacen.max_bytes:
            raise VideoMuyGrande(f"El video supera el máximo de {config.max_mb} MB.")
        return await almacen.guardar(nombre, request.stream())

    app.include_router(api)
    app.mount("/", StaticFiles(directory=DIR_ESTATICO, html=True), name="web")
    return app
