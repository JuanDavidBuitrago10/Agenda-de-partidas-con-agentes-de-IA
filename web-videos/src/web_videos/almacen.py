"""Almacén de videos en disco.

Todo lo que toca el sistema de archivos vive aquí; la API solo traduce errores a HTTP.
"""

import io
import logging
import os
import re
import unicodedata
import uuid
import zipfile
from collections.abc import AsyncIterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

log = logging.getLogger(__name__)

LARGO_MAXIMO_NOMBRE = 200
TAMANO_BLOQUE = 1024 * 1024
DIR_TEMPORAL = ".subiendo"

# Letras (incluidas tildes y ñ), dígitos, guion bajo, espacio y unos pocos signos.
# Nada de / ni \: el nombre nunca puede salir de la carpeta del almacén.
_PATRON_NOMBRE = re.compile(r"^[\w\-. ()\[\]]+\.mp4$", re.IGNORECASE)
# Nombres que Windows reserva para dispositivos, con cualquier extensión.
_RESERVADOS_WINDOWS = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefijo}{n}" for prefijo in ("COM", "LPT") for n in range(1, 10)
}


class ErrorAlmacen(Exception):
    """Base de los errores del almacén."""


class NombreInvalido(ErrorAlmacen):
    pass


class VideoDuplicado(ErrorAlmacen):
    pass


class VideoMuyGrande(ErrorAlmacen):
    pass


class NoEsMp4(ErrorAlmacen):
    pass


class VideoNoEncontrado(ErrorAlmacen):
    pass


class VideoEnUso(ErrorAlmacen):
    pass


class InfoVideo(BaseModel):
    nombre: str
    tamano_bytes: int
    modificado: datetime


def validar_nombre(nombre: str) -> str:
    """Devuelve el nombre normalizado o lanza NombreInvalido.

    Un nombre raro se rechaza en vez de "arreglarse": así quien sube sabe con qué
    nombre quedó el archivo y el cliente lo puede pedir exactamente igual.
    """
    nombre = unicodedata.normalize("NFC", nombre)
    if not 0 < len(nombre) <= LARGO_MAXIMO_NOMBRE:
        raise NombreInvalido(f"El nombre debe tener entre 1 y {LARGO_MAXIMO_NOMBRE} caracteres.")
    if not _PATRON_NOMBRE.fullmatch(nombre):
        raise NombreInvalido(
            "El nombre debe terminar en .mp4 y usar solo letras, números, espacios y - _ . ( ) [ ]."
        )
    if nombre.startswith(".") or nombre.startswith(" "):
        raise NombreInvalido("El nombre no puede empezar con punto ni con espacio.")
    if nombre.split(".")[0].strip().upper() in _RESERVADOS_WINDOWS:
        raise NombreInvalido("Ese nombre está reservado por el sistema operativo.")
    return nombre


def parece_mp4(cabecera: bytes) -> bool:
    """Un MP4 (ISO BMFF) empieza con una caja 'ftyp': 4 bytes de tamaño y luego 'ftyp'."""
    return len(cabecera) >= 8 and cabecera[4:8] == b"ftyp"


class Almacen:
    def __init__(self, directorio: Path, max_bytes: int) -> None:
        self.directorio = directorio
        self.max_bytes = max_bytes
        self._temporal = directorio / DIR_TEMPORAL
        self._temporal.mkdir(parents=True, exist_ok=True)
        # Restos de subidas cortadas por un reinicio: nunca se van a completar.
        for resto in self._temporal.iterdir():
            resto.unlink(missing_ok=True)

    def listar(self) -> list[InfoVideo]:
        videos = [
            self._info(ruta)
            for ruta in self.directorio.iterdir()
            if ruta.is_file() and ruta.suffix.lower() == ".mp4"
        ]
        return sorted(videos, key=lambda v: v.nombre.lower())

    def ruta(self, nombre: str) -> Path:
        ruta = self.directorio / validar_nombre(nombre)
        if not ruta.is_file():
            raise VideoNoEncontrado(f"No existe el video {nombre!r}.")
        return ruta

    def existe(self, nombre: str) -> bool:
        return (self.directorio / validar_nombre(nombre)).exists()

    async def guardar(self, nombre: str, partes: AsyncIterable[bytes]) -> InfoVideo:
        """Escribe el video por partes y lo publica solo si llegó completo y válido.

        Se escribe primero en .subiendo/ para que una subida a medias nunca aparezca
        en la lista ni se pueda descargar.
        """
        nombre = validar_nombre(nombre)
        destino = self.directorio / nombre
        # Comprobación temprana: evita recibir 2 GB para luego rechazarlos.
        if destino.exists():
            raise VideoDuplicado(f"Ya existe un video llamado {nombre!r}.")

        temporal = self._temporal / f"{uuid.uuid4().hex}.parcial"
        try:
            total = 0
            cabecera = b""
            with temporal.open("xb") as archivo:
                async for parte in partes:
                    total += len(parte)
                    if total > self.max_bytes:
                        raise VideoMuyGrande(
                            f"El video supera el máximo de {self.max_bytes // (1024 * 1024)} MB."
                        )
                    if len(cabecera) < 8:
                        cabecera += parte[: 8 - len(cabecera)]
                    archivo.write(parte)
            if not parece_mp4(cabecera):
                raise NoEsMp4("El contenido no es un video MP4.")
            self._publicar(temporal, destino)
        finally:
            temporal.unlink(missing_ok=True)

        log.info("Video guardado: %s (%d bytes)", nombre, total)
        return self._info(destino)

    def eliminar(self, nombre: str) -> None:
        ruta = self.ruta(nombre)
        try:
            ruta.unlink()
        except FileNotFoundError as error:
            # Otra petición lo borró entre ruta() y unlink().
            raise VideoNoEncontrado(f"No existe el video {nombre!r}.") from error
        except PermissionError as error:
            # En Windows no se puede borrar un archivo abierto: pasa si alguien lo
            # está descargando en este momento.
            raise VideoEnUso(
                f"El video {ruta.name!r} se está descargando; intenta de nuevo más tarde."
            ) from error
        log.info("Video eliminado: %s", ruta.name)

    def zip_en_flujo(self, nombres: list[str]) -> Iterator[bytes]:
        """Valida todos los nombres ya y devuelve un generador con el ZIP por partes.

        Los nombres se resuelven antes de empezar a enviar: un 404 tiene que salir
        como respuesta, no como un ZIP cortado a la mitad.
        """
        rutas = [self.ruta(nombre) for nombre in dict.fromkeys(nombres)]
        return _generar_zip(rutas)

    @staticmethod
    def _publicar(temporal: Path, destino: Path) -> None:
        # os.link falla si el destino ya existe, así que dos subidas simultáneas con el
        # mismo nombre no se pisan (os.replace sí sobrescribiría en Linux).
        try:
            os.link(temporal, destino)
        except FileExistsError as error:
            raise VideoDuplicado(f"Ya existe un video llamado {destino.name!r}.") from error
        except OSError:
            # Sistemas de archivos sin enlaces duros (FAT, exFAT).
            if destino.exists():
                raise VideoDuplicado(f"Ya existe un video llamado {destino.name!r}.") from None
            os.replace(temporal, destino)

    @staticmethod
    def _info(ruta: Path) -> InfoVideo:
        datos = ruta.stat()
        return InfoVideo(
            nombre=ruta.name,
            tamano_bytes=datos.st_size,
            modificado=datetime.fromtimestamp(datos.st_mtime, tz=UTC),
        )


class _Recolector(io.RawIOBase):
    """Destino de escritura para zipfile que acumula bytes hasta que se vacían.

    No permite seek, así que zipfile escribe en modo flujo: el ZIP sale mientras se
    lee cada video, sin copiarlo entero a memoria ni a un archivo temporal.
    """

    def __init__(self) -> None:
        self._partes: list[bytes] = []

    def writable(self) -> bool:
        return True

    def write(self, datos: bytes | bytearray | memoryview) -> int:  # type: ignore[override]
        self._partes.append(bytes(datos))
        return len(datos)

    def vaciar(self) -> bytes:
        datos = b"".join(self._partes)
        self._partes.clear()
        return datos


def _generar_zip(rutas: list[Path]) -> Iterator[bytes]:
    recolector = _Recolector()
    # ZIP_STORED: un mp4 ya viene comprimido; volver a comprimirlo solo gasta CPU.
    with zipfile.ZipFile(recolector, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for ruta in rutas:
            info = zipfile.ZipInfo.from_file(ruta, arcname=ruta.name)
            info.compress_type = zipfile.ZIP_STORED
            # force_zip64: en modo flujo zipfile no puede corregir la cabecera después,
            # y un video de 2 GB más otros puede pasar los 4 GB del ZIP clásico.
            with ruta.open("rb") as origen, zf.open(info, "w", force_zip64=True) as destino:
                while bloque := origen.read(TAMANO_BLOQUE):
                    destino.write(bloque)
                    if datos := recolector.vaciar():
                        yield datos
            if datos := recolector.vaciar():
                yield datos
    if datos := recolector.vaciar():
        yield datos
