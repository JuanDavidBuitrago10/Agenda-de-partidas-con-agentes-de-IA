"""API HTTP y web de subida.

Rutas (todas las de /api exigen la cabecera X-API-Key):
    GET  /api/videos                        nombres de los videos
    GET  /api/videos/descargar              todos los videos en un ZIP
    GET  /api/videos/descargar?nombre=a.mp4&nombre=b.mp4   los elegidos en un ZIP
    GET  /api/videos/{nombre}               un video
    PUT  /api/videos/{nombre}               subir un video (cuerpo = bytes del mp4)
    DELETE /api/videos/{nombre}             eliminar un video
    GET  /                                  web para subir
"""

import logging
import secrets
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles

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

_CODIGOS: dict[type[ErrorAlmacen], int] = {
    NombreInvalido: status.HTTP_400_BAD_REQUEST,
    VideoNoEncontrado: status.HTTP_404_NOT_FOUND,
    VideoDuplicado: status.HTTP_409_CONFLICT,
    VideoEnUso: status.HTTP_409_CONFLICT,
    VideoMuyGrande: status.HTTP_413_CONTENT_TOO_LARGE,
    NoEsMp4: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
}

_cabecera_llave = APIKeyHeader(name="X-API-Key", auto_error=False)


def crear_app(config: Configuracion | None = None) -> FastAPI:
    config = config or Configuracion()
    # Falla al arrancar, no en la primera petición, si no hay llave.
    llave = config.requerir_llave().encode()
    almacen = Almacen(config.dir_almacen, config.max_bytes)

    def verificar_llave(recibida: Annotated[str | None, Depends(_cabecera_llave)]) -> None:
        # compare_digest tarda lo mismo acierte o no: no deja adivinar la llave por tiempos.
        if recibida is None or not secrets.compare_digest(recibida.encode(), llave):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Llave inválida o ausente.")

    app = FastAPI(title="Web de videos", version="0.1.0")
    api = APIRouter(prefix="/api", dependencies=[Depends(verificar_llave)], tags=["videos"])

    @app.exception_handler(ErrorAlmacen)
    async def error_almacen(_: Request, error: ErrorAlmacen) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=_CODIGOS[type(error)])

    @api.get("/videos", response_model=list[InfoVideo])
    def listar() -> list[InfoVideo]:
        return almacen.listar()

    # Va antes de /videos/{nombre} para que "descargar" no se tome como un nombre.
    @api.get("/videos/descargar", response_class=StreamingResponse)
    def descargar_zip(
        nombre: Annotated[list[str] | None, Query(description="Repetible. Sin él: todos.")] = None,
    ) -> StreamingResponse:
        nombres = nombre or [video.nombre for video in almacen.listar()]
        if not nombres:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No hay videos para descargar.")
        partes = almacen.zip_en_flujo(nombres)
        log.info("Descarga ZIP de %d video(s)", len(set(nombres)))
        return StreamingResponse(
            partes,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="videos.zip"'},
        )

    @api.get("/videos/{nombre}", response_class=FileResponse)
    def descargar(nombre: str) -> FileResponse:
        ruta = almacen.ruta(nombre)
        log.info("Descarga de %s", ruta.name)
        return FileResponse(ruta, media_type="video/mp4", filename=ruta.name)

    @api.put("/videos/{nombre}", response_model=InfoVideo, status_code=status.HTTP_201_CREATED)
    async def subir(nombre: str, request: Request) -> InfoVideo:
        largo = request.headers.get("content-length")
        if largo is not None and largo.isdigit() and int(largo) > almacen.max_bytes:
            raise VideoMuyGrande(f"El video supera el máximo de {config.max_mb} MB.")
        return await almacen.guardar(nombre, request.stream())

    @api.delete("/videos/{nombre}", status_code=status.HTTP_204_NO_CONTENT)
    def eliminar(nombre: str) -> None:
        almacen.eliminar(nombre)

    app.include_router(api)
    app.mount("/", StaticFiles(directory=DIR_ESTATICO, html=True), name="web")
    return app
