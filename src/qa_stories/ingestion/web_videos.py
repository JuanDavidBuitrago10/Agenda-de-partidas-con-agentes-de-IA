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
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from qa_stories.ingestion.base import (
    MeetingNotFound,
    MeetingSource,
    RawMeeting,
    short_id,
)
from qa_stories.ingestion.meet_models import (
    ConferenceRecord,
    ListParticipantsResponse,
    ListRecordingsResponse,
    ListTranscriptEntriesResponse,
    Recording,
)

log = logging.getLogger(__name__)

# La descarga de un video de 2 GB puede tardar minutos; lo que importa es que
# la conexión no se quede muda. Por eso hay tiempo de espera por lectura, no total.
_TIMEOUT = httpx.Timeout(30.0, read=300.0)
_CHUNK_SIZE = 1024 * 1024
SPACE = "web-videos"


class WebVideosError(RuntimeError):
    """El servicio de videos no respondió como se esperaba (apagado, llave, formato)."""


class VideoInfo(BaseModel):
    """Un elemento de ``GET /api/videos``.

    The web-videos API answers in Spanish; the aliases keep its field names.
    """

    model_config = ConfigDict(populate_by_name=True)

    name: str = Field(alias="nombre")
    size_bytes: int = Field(alias="tamano_bytes")
    modified: AwareDatetime = Field(alias="modificado")


_video_list = TypeAdapter(list[VideoInfo])


def id_from_name(name: str) -> str:
    """``Reunión QA (PO) 1.mp4`` → ``reunion-qa-po-1``.

    Quita la extensión y las tildes, pasa a minúsculas y cambia cada tramo de
    caracteres que no sean letras o números por un guion.
    """
    base = name.removesuffix(".mp4").removesuffix(".MP4")
    ascii_name = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")


# --- Cabecera mvhd del MP4 ---------------------------------------------------------

_MP4_EPOCH = datetime(1904, 1, 1, tzinfo=UTC)


class Mp4Header(BaseModel):
    created: datetime | None
    duration_s: float | None


def _boxes(file_obj: BinaryIO, end: int) -> list[tuple[bytes, int, int]]:
    """``(tipo, inicio del contenido, fin)`` de cada caja entre la posición actual y ``fin``."""
    boxes = []
    while file_obj.tell() + 8 <= end:
        start = file_obj.tell()
        size, type = struct.unpack(">I4s", file_obj.read(8))
        header = 8
        if size == 1:
            (size,) = struct.unpack(">Q", file_obj.read(8))
            header = 16
        elif size == 0:
            size = end - start
        if size < header or start + size > end:
            break  # caja corrupta o archivo truncado: se usa lo leído hasta aquí
        boxes.append((type, start + header, start + size))
        file_obj.seek(start + size)
    return boxes


def read_mp4_header(path: Path) -> Mp4Header:
    """Fecha de creación y duración de la caja ``moov/mvhd`` de un MP4.

    Devuelve ``None`` en lo que no se pueda leer: el que llama decide qué usar
    en su lugar. Una fecha 0 (1904-01-01) significa "sin fecha".
    """
    empty = Mp4Header(created=None, duration_s=None)
    with path.open("rb") as file_obj:
        end = path.stat().st_size
        moov = next((c for c in _boxes(file_obj, end) if c[0] == b"moov"), None)
        if moov is None:
            return empty
        file_obj.seek(moov[1])
        mvhd = next((c for c in _boxes(file_obj, moov[2]) if c[0] == b"mvhd"), None)
        if mvhd is None:
            return empty
        file_obj.seek(mvhd[1])
        data = file_obj.read(mvhd[2] - mvhd[1])
    try:
        if data[0] == 1:
            created_s, _mod, timescale, duration = struct.unpack(">QQIQ", data[4:32])
        else:
            created_s, _mod, timescale, duration = struct.unpack(">IIII", data[4:20])
    except (struct.error, IndexError):
        return empty
    return Mp4Header(
        created=_MP4_EPOCH + timedelta(seconds=created_s) if created_s else None,
        duration_s=duration / timescale if timescale and duration else None,
    )


# --- Fuente --------------------------------------------------------------------------


class WebVideosSource(MeetingSource):
    def __init__(
        self,
        url: str,
        api_key: str,
        cache_dir: Path,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """``transporte`` solo se pasa en pruebas, para responder sin red."""
        self._url = url.rstrip("/")
        self._cache_dir = cache_dir
        self._client = httpx.Client(
            base_url=self._url,
            headers={
                "X-API-Key": api_key,
                # Con el plan gratis de ngrok, sin esta cabecera llega una página
                # HTML de aviso en vez de la respuesta de la API.
                "ngrok-skip-browser-warning": "1",
            },
            timeout=_TIMEOUT,
            transport=transport,
        )

    # --- API ---

    def _check(self, response: httpx.Response) -> None:
        # Un error de ngrok (p. ej. ERR_NGROK_3200, túnel apagado) llega como 404 con
        # la cabecera ``Ngrok-Error-Code``: no es "video inexistente", es el servicio caído.
        ngrok_code = response.headers.get("Ngrok-Error-Code")
        if ngrok_code:
            raise WebVideosError(
                f"El servicio de videos en {self._url} no está encendido (ngrok {ngrok_code}). "
                "Solo responde mientras el equipo que lo aloja lo tenga prendido."
            )
        if response.status_code == 401:
            raise WebVideosError(
                "El servicio de videos rechazó la llave. Revisa QA_WEB_VIDEOS_API_KEY."
            )
        if response.status_code == 404:
            raise MeetingNotFound("El servicio de videos ya no tiene ese video.")
        if response.is_error:
            raise WebVideosError(
                f"El servicio de videos respondió {response.status_code} en "
                f"{response.request.url.path}."
            )

    def list_videos(self) -> list[VideoInfo]:
        """Los videos que hay en el servicio, con su ID de reunión ya calculable."""
        try:
            response = self._client.get("/api/videos")
        except httpx.HTTPError as error:
            raise WebVideosError(
                f"No se pudo conectar con el servicio de videos en {self._url}: {error}. "
                "¿Está encendido? (solo responde mientras el equipo que lo aloja lo tenga "
                "prendido)."
            ) from error
        self._check(response)
        try:
            return _video_list.validate_json(response.content)
        except ValidationError as error:
            raise WebVideosError(
                "El servicio de videos no devolvió la lista esperada (¿la URL apunta a otra "
                "página?)."
            ) from error

    def _find(self, call_id: str) -> VideoInfo:
        call_id = short_id(call_id)
        videos = self.list_videos()
        matches = [v for v in videos if id_from_name(v.name) == call_id]
        if len(matches) > 1:
            names = ", ".join(repr(v.name) for v in matches)
            raise MeetingNotFound(
                f"Varios videos dan el ID {call_id!r} ({names}); renombra uno en el servicio."
            )
        if not matches:
            available = ", ".join(sorted(id_from_name(v.name) for v in videos))
            raise MeetingNotFound(
                f"No hay un video con ID {call_id!r} en el servicio. "
                f"Disponibles: {available or '(ninguno)'}. Usa qa videos para ver los nombres."
            )
        return matches[0]

    def _download(self, video: VideoInfo, destination: Path) -> None:
        tmp_path = destination.with_name(destination.name + ".tmp")
        try:
            with (
                self._client.stream(
                    "POST", "/api/videos/descargar-uno", json={"nombre": video.name}
                ) as response,
            ):
                self._check(response)
                with tmp_path.open("wb") as file_obj:
                    for chunk in response.iter_bytes(_CHUNK_SIZE):
                        file_obj.write(chunk)
        except httpx.HTTPError as error:
            tmp_path.unlink(missing_ok=True)
            raise WebVideosError(f"Falló la descarga de {video.name!r}: {error}") from error
        os.replace(tmp_path, destination)

    # --- Caché ---

    @staticmethod
    def _fingerprint(video: VideoInfo) -> str:
        # La API no da un checksum. Tamaño + fecha de subida cambian si alguien
        # borra el video y sube otro con el mismo nombre (el servicio nunca
        # sobrescribe), que es la única forma de que cambie.
        return f"{SPACE}:{video.size_bytes}:{video.modified.isoformat()}"

    def _cached(self, call_id: str, video: VideoInfo) -> Path:
        """Ruta del video en la caché, descargándolo si falta o cambió."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_dir / f"{call_id}.mp4"
        fingerprint_path = path.with_suffix(".huella")
        fingerprint = self._fingerprint(video)
        if (
            path.is_file()
            and fingerprint_path.is_file()
            and fingerprint_path.read_text(encoding="utf-8") == fingerprint
        ):
            return path
        log.info(
            "descargando video",
            extra={"video": video.name, "mb": round(video.size_bytes / 1e6, 1)},
        )
        self._download(video, path)
        fingerprint_path.write_text(fingerprint, encoding="utf-8")
        return path

    # --- FuenteDeReunion ---

    def fetch(self, call_id: str) -> RawMeeting:
        call_id = short_id(call_id)
        video = self._find(call_id)
        header = read_mp4_header(self._cached(call_id, video))
        start = header.created or video.modified
        if header.created is None:
            log.warning(
                "el MP4 no trae fecha de grabación: se usa la fecha de subida",
                extra={"video": video.name},
            )
        end = start + timedelta(seconds=header.duration_s or 0)
        resource = f"conferenceRecords/{call_id}"
        return RawMeeting(
            record=ConferenceRecord(
                name=resource, start_time=start, end_time=end, space=f"{SPACE}/{video.name}"
            ),
            participants=ListParticipantsResponse(),
            recordings=ListRecordingsResponse(
                recordings=[
                    Recording(
                        name=f"{resource}/recordings/{SPACE}",
                        state="FILE_GENERATED",
                        start_time=start,
                        end_time=end,
                    )
                ]
            ),
            transcript_entries=ListTranscriptEntriesResponse(),
        )

    def video_fingerprint(self, call_id: str, recording: Recording) -> str | None:
        return self._fingerprint(self._find(call_id))

    def download_video(self, call_id: str, recording: Recording, destination: Path) -> None:
        call_id = short_id(call_id)
        source = self._cached(call_id, self._find(call_id))
        destination.unlink(missing_ok=True)
        try:
            os.link(source, destination)
        except OSError:
            # Otro disco o un sistema de archivos sin hard links: se copia.
            shutil.copyfile(source, destination)
