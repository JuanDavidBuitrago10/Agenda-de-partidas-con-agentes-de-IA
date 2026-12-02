"""Fuente ``web-videos``: grabaciones de Meet subidas al servicio de videos del equipo.

El servicio (``web-videos/README.md``) guarda MP4 y los entrega por una API
con la cabecera ``X-API-Key``. Para el pipeline es una fuente más: devuelve una
``ReunionCruda`` con la forma de la Meet API, igual que la simulada, así que
nada después de la ingesta sabe de dónde salió el video.

Decisiones:

- **Un video es una llamada con una sola grabación.** No hay transcript de
  Meet ni participantes: la voz sale del audio del video en el
  preprocesamiento (``pipeline._eventos_voz``).
- **ID de la reunión = nombre del video normalizado** (``id_desde_nombre``):
  ``Reunión QA (PO) 1.mp4`` → ``reunion-qa-po-1``. Así cabe en el patrón de
  ``id_corto`` y sirve de nombre de carpeta. Si dos videos dan el mismo ID se
  rechaza en vez de elegir uno. ``qa videos`` muestra la correspondencia.
- **Fecha = la de grabación del MP4** (``creation_time`` de la cabecera
  ``mvhd``) y, si no la trae, la fecha de subida que informa la API. La
  duración también sale de ``mvhd``.
- **Caché de descarga.** La interfaz pide los metadatos (``obtener``) antes del
  video, pero la fecha está dentro del video. Por eso ``obtener`` lo descarga
  una vez a ``<dir_cache>/<id>.mp4`` y ``descargar_video`` lo enlaza (hard
  link: no ocupa el doble de disco) en la carpeta de la reunión. Mientras el
  tamaño y la fecha de subida no cambien, no se vuelve a descargar.
- La cabecera ``mvhd`` se lee aquí en Python, sin ffprobe: la ingesta no debe
  depender de ``preprocesamiento/`` y la cabecera es un formato estable.
"""

import logging
import os
import re
import shutil
import struct
import unicodedata
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import BinaryIO

import httpx
from pydantic import AwareDatetime, BaseModel, TypeAdapter, ValidationError

from qa_historias.ingesta.base import (
    FuenteDeReunion,
    ReunionCruda,
    ReunionNoEncontrada,
    id_corto,
)
from qa_historias.ingesta.modelos_meet import (
    ConferenceRecord,
    ListParticipantsResponse,
    ListRecordingsResponse,
    ListTranscriptEntriesResponse,
    Recording,
)

log = logging.getLogger(__name__)

# La descarga de un video de 2 GB puede tardar minutos; lo que importa es que
# la conexión no se quede muda. Por eso hay tiempo de espera por lectura, no total.
_TIEMPO_ESPERA = httpx.Timeout(30.0, read=300.0)
_TAMANO_PARTE = 1024 * 1024
ESPACIO = "web-videos"


class ErrorWebVideos(RuntimeError):
    """El servicio de videos no respondió como se esperaba (apagado, llave, formato)."""


class InfoVideo(BaseModel):
    """Un elemento de ``GET /api/videos``."""

    nombre: str
    tamano_bytes: int
    modificado: AwareDatetime


_lista_videos = TypeAdapter(list[InfoVideo])


def id_desde_nombre(nombre: str) -> str:
    """``Reunión QA (PO) 1.mp4`` → ``reunion-qa-po-1``.

    Quita la extensión y las tildes, pasa a minúsculas y cambia cada tramo de
    caracteres que no sean letras o números por un guion.
    """
    base = nombre.removesuffix(".mp4").removesuffix(".MP4")
    sin_tildes = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", sin_tildes.lower()).strip("-")


# --- Cabecera mvhd del MP4 ---------------------------------------------------------

_EPOCA_MP4 = datetime(1904, 1, 1, tzinfo=UTC)


class CabeceraMp4(BaseModel):
    creado: datetime | None
    duracion_s: float | None


def _cajas(archivo: BinaryIO, fin: int) -> list[tuple[bytes, int, int]]:
    """``(tipo, inicio del contenido, fin)`` de cada caja entre la posición actual y ``fin``."""
    cajas = []
    while archivo.tell() + 8 <= fin:
        inicio = archivo.tell()
        tamano, tipo = struct.unpack(">I4s", archivo.read(8))
        cabecera = 8
        if tamano == 1:
            (tamano,) = struct.unpack(">Q", archivo.read(8))
            cabecera = 16
        elif tamano == 0:
            tamano = fin - inicio
        if tamano < cabecera or inicio + tamano > fin:
            break  # caja corrupta o archivo truncado: se usa lo leído hasta aquí
        cajas.append((tipo, inicio + cabecera, inicio + tamano))
        archivo.seek(inicio + tamano)
    return cajas


def leer_cabecera_mp4(ruta: Path) -> CabeceraMp4:
    """Fecha de creación y duración de la caja ``moov/mvhd`` de un MP4.

    Devuelve ``None`` en lo que no se pueda leer: el que llama decide qué usar
    en su lugar. Una fecha 0 (1904-01-01) significa "sin fecha".
    """
    vacia = CabeceraMp4(creado=None, duracion_s=None)
    with ruta.open("rb") as archivo:
        fin = ruta.stat().st_size
        moov = next((c for c in _cajas(archivo, fin) if c[0] == b"moov"), None)
        if moov is None:
            return vacia
        archivo.seek(moov[1])
        mvhd = next((c for c in _cajas(archivo, moov[2]) if c[0] == b"mvhd"), None)
        if mvhd is None:
            return vacia
        archivo.seek(mvhd[1])
        datos = archivo.read(mvhd[2] - mvhd[1])
    try:
        if datos[0] == 1:
            creado_s, _mod, escala, duracion = struct.unpack(">QQIQ", datos[4:32])
        else:
            creado_s, _mod, escala, duracion = struct.unpack(">IIII", datos[4:20])
    except (struct.error, IndexError):
        return vacia
    return CabeceraMp4(
        creado=_EPOCA_MP4 + timedelta(seconds=creado_s) if creado_s else None,
        duracion_s=duracion / escala if escala and duracion else None,
    )


# --- Fuente --------------------------------------------------------------------------


class FuenteWebVideos(FuenteDeReunion):
    def __init__(
        self,
        url: str,
        llave: str,
        dir_cache: Path,
        transporte: httpx.BaseTransport | None = None,
    ) -> None:
        """``transporte`` solo se pasa en pruebas, para responder sin red."""
        self._url = url.rstrip("/")
        self._dir_cache = dir_cache
        self._cliente = httpx.Client(
            base_url=self._url,
            headers={
                "X-API-Key": llave,
                # Con el plan gratis de ngrok, sin esta cabecera llega una página
                # HTML de aviso en vez de la respuesta de la API.
                "ngrok-skip-browser-warning": "1",
            },
            timeout=_TIEMPO_ESPERA,
            transport=transporte,
        )

    # --- API ---

    def _revisar(self, respuesta: httpx.Response) -> None:
        # Un error de ngrok (p. ej. ERR_NGROK_3200, túnel apagado) llega como 404 con
        # la cabecera ``Ngrok-Error-Code``: no es "video inexistente", es el servicio caído.
        codigo_ngrok = respuesta.headers.get("Ngrok-Error-Code")
        if codigo_ngrok:
            raise ErrorWebVideos(
                f"El servicio de videos en {self._url} no está encendido (ngrok {codigo_ngrok}). "
                "Solo responde mientras el equipo que lo aloja lo tenga prendido."
            )
        if respuesta.status_code == 401:
            raise ErrorWebVideos(
                "El servicio de videos rechazó la llave. Revisa QA_WEB_VIDEOS_API_KEY."
            )
        if respuesta.status_code == 404:
            raise ReunionNoEncontrada("El servicio de videos ya no tiene ese video.")
        if respuesta.is_error:
            raise ErrorWebVideos(
                f"El servicio de videos respondió {respuesta.status_code} en "
                f"{respuesta.request.url.path}."
            )

    def listar(self) -> list[InfoVideo]:
        """Los videos que hay en el servicio, con su ID de reunión ya calculable."""
        try:
            respuesta = self._cliente.get("/api/videos")
        except httpx.HTTPError as error:
            raise ErrorWebVideos(
                f"No se pudo conectar con el servicio de videos en {self._url}: {error}. "
                "¿Está encendido? (solo responde mientras el equipo que lo aloja lo tenga "
                "prendido)."
            ) from error
        self._revisar(respuesta)
        try:
            return _lista_videos.validate_json(respuesta.content)
        except ValidationError as error:
            raise ErrorWebVideos(
                "El servicio de videos no devolvió la lista esperada (¿la URL apunta a otra "
                "página?)."
            ) from error

    def _buscar(self, id_llamada: str) -> InfoVideo:
        id_llamada = id_corto(id_llamada)
        videos = self.listar()
        iguales = [v for v in videos if id_desde_nombre(v.nombre) == id_llamada]
        if len(iguales) > 1:
            nombres = ", ".join(repr(v.nombre) for v in iguales)
            raise ReunionNoEncontrada(
                f"Varios videos dan el ID {id_llamada!r} ({nombres}); renombra uno en el servicio."
            )
        if not iguales:
            disponibles = ", ".join(sorted(id_desde_nombre(v.nombre) for v in videos))
            raise ReunionNoEncontrada(
                f"No hay un video con ID {id_llamada!r} en el servicio. "
                f"Disponibles: {disponibles or '(ninguno)'}. Usa qa videos para ver los nombres."
            )
        return iguales[0]

    def _descargar(self, video: InfoVideo, destino: Path) -> None:
        temporal = destino.with_name(destino.name + ".tmp")
        try:
            with (
                self._cliente.stream(
                    "POST", "/api/videos/descargar-uno", json={"nombre": video.nombre}
                ) as respuesta,
            ):
                self._revisar(respuesta)
                with temporal.open("wb") as archivo:
                    for parte in respuesta.iter_bytes(_TAMANO_PARTE):
                        archivo.write(parte)
        except httpx.HTTPError as error:
            temporal.unlink(missing_ok=True)
            raise ErrorWebVideos(f"Falló la descarga de {video.nombre!r}: {error}") from error
        os.replace(temporal, destino)

    # --- Caché ---

    @staticmethod
    def _huella(video: InfoVideo) -> str:
        # La API no da un checksum. Tamaño + fecha de subida cambian si alguien
        # borra el video y sube otro con el mismo nombre (el servicio nunca
        # sobrescribe), que es la única forma de que cambie.
        return f"{ESPACIO}:{video.tamano_bytes}:{video.modificado.isoformat()}"

    def _en_cache(self, id_llamada: str, video: InfoVideo) -> Path:
        """Ruta del video en la caché, descargándolo si falta o cambió."""
        self._dir_cache.mkdir(parents=True, exist_ok=True)
        ruta = self._dir_cache / f"{id_llamada}.mp4"
        ruta_huella = ruta.with_suffix(".huella")
        huella = self._huella(video)
        if (
            ruta.is_file()
            and ruta_huella.is_file()
            and ruta_huella.read_text(encoding="utf-8") == huella
        ):
            return ruta
        log.info(
            "descargando video",
            extra={"video": video.nombre, "mb": round(video.tamano_bytes / 1e6, 1)},
        )
        self._descargar(video, ruta)
        ruta_huella.write_text(huella, encoding="utf-8")
        return ruta

    # --- FuenteDeReunion ---

    def obtener(self, id_llamada: str) -> ReunionCruda:
        id_llamada = id_corto(id_llamada)
        video = self._buscar(id_llamada)
        cabecera = leer_cabecera_mp4(self._en_cache(id_llamada, video))
        inicio = cabecera.creado or video.modificado
        if cabecera.creado is None:
            log.warning(
                "el MP4 no trae fecha de grabación: se usa la fecha de subida",
                extra={"video": video.nombre},
            )
        fin = inicio + timedelta(seconds=cabecera.duracion_s or 0)
        recurso = f"conferenceRecords/{id_llamada}"
        return ReunionCruda(
            registro=ConferenceRecord(
                name=recurso, start_time=inicio, end_time=fin, space=f"{ESPACIO}/{video.nombre}"
            ),
            participantes=ListParticipantsResponse(),
            grabaciones=ListRecordingsResponse(
                recordings=[
                    Recording(
                        name=f"{recurso}/recordings/{ESPACIO}",
                        state="FILE_GENERATED",
                        start_time=inicio,
                        end_time=fin,
                    )
                ]
            ),
            entradas_transcript=ListTranscriptEntriesResponse(),
        )

    def huella_video(self, id_llamada: str, grabacion: Recording) -> str | None:
        return self._huella(self._buscar(id_llamada))

    def descargar_video(self, id_llamada: str, grabacion: Recording, destino: Path) -> None:
        id_llamada = id_corto(id_llamada)
        origen = self._en_cache(id_llamada, self._buscar(id_llamada))
        destino.unlink(missing_ok=True)
        try:
            os.link(origen, destino)
        except OSError:
            # Otro disco o un sistema de archivos sin hard links: se copia.
            shutil.copyfile(origen, destino)
