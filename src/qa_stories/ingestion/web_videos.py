"""Fuente ``web-videos``: grabaciones de Meet subidas al servicio de videos del equipo.

El servicio (``web-videos/README.md``) guarda MP4 y los entrega por una API
con la cabecera ``X-API-Key``. Para el pipeline es una fuente más: devuelve una
``ReunionCruda`` con la forma de la Meet API, igual que la simulada, así que
nada después de la ingesta sabe de dónde salió el video.

Decisiones:

- **Un video es una llamada con una sola grabación.** No hay transcript de
  Meet ni participantes: la voz sale del audio del video en el
  preprocesamiento (``pipeline._eventos_voz``).
- **Meeting ID = checksum of the video content**: ``vid-`` + the first 12 hex
  characters of its SHA-256 (``vid-3f9a2c7d1e4b``). The same video uploaded
  twice is the same meeting (never processed or paid for twice), renaming it
  does not change its ID, and no separate registry has to survive: the ID can
  always be recomputed from the file. The original file name is kept as the
  meeting title (``space``). The person refers to a video by its name the
  first time (``qa ingest --modo web-videos --reunion "<nombre>"``); the ID is
  computed while downloading, without reading the file twice.
- **Fecha = la de grabación del MP4** (``creation_time`` de la cabecera
  ``mvhd``) y, si no la trae, la fecha de subida que informa la API. La
  duración también sale de ``mvhd``.
- **Download cache with an index.** ``<cache_dir>/<id>.mp4`` holds each video
  once; ``<cache_dir>/index.json`` maps what the API reports (size + upload
  date) to the ID and checksum, so a video is downloaded only once and an
  ingested video can be read again without the service. ``download_video``
  hard-links the cached file into the meeting folder (no extra disk space).
- La cabecera ``mvhd`` se lee aquí en Python, sin ffprobe: la ingesta no debe
  depender de ``preprocesamiento/`` y la cabecera es un formato estable.
"""

import hashlib
import logging
import os
import re
import shutil
import struct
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


VIDEO_ID_PREFIX = "vid-"
VIDEO_ID_HEX = 12
_VIDEO_ID = re.compile(rf"^{VIDEO_ID_PREFIX}[0-9a-f]{{{VIDEO_ID_HEX}}}$")
INDEX_FILE = "index.json"


def video_id(sha256_hex: str) -> str:
    """``vid-`` + the first 12 hex characters of the content checksum."""
    return f"{VIDEO_ID_PREFIX}{sha256_hex[:VIDEO_ID_HEX]}"


def is_video_id(reference: str) -> bool:
    return bool(_VIDEO_ID.match(reference))


class CacheEntry(BaseModel):
    """A downloaded video: its ID, checksum and what the service said about it."""

    id: str
    sha256: str
    name: str
    size_bytes: int
    modified: AwareDatetime


class CacheIndex(BaseModel):
    # Key: what the API reports, size + upload date (``_api_key``).
    entries: dict[str, CacheEntry] = {}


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

    def _download(self, video: VideoInfo, destination: Path) -> str:
        """Streams the video to ``destination`` and returns its SHA-256."""
        tmp_path = destination.with_name(destination.name + ".tmp")
        checksum = hashlib.sha256()
        try:
            with (
                self._client.stream(
                    "POST", "/api/videos/descargar-uno", json={"nombre": video.name}
                ) as response,
            ):
                self._check(response)
                with tmp_path.open("wb") as file_obj:
                    for chunk in response.iter_bytes(_CHUNK_SIZE):
                        checksum.update(chunk)
                        file_obj.write(chunk)
        except httpx.HTTPError as error:
            tmp_path.unlink(missing_ok=True)
            raise WebVideosError(f"Falló la descarga de {video.name!r}: {error}") from error
        os.replace(tmp_path, destination)
        return checksum.hexdigest()

    # --- Cache ---

    @staticmethod
    def _api_key(video: VideoInfo) -> str:
        # The API gives no checksum. Size + upload date identify an upload: the
        # service never overwrites, so a changed video is a new upload.
        return f"{video.size_bytes}:{video.modified.isoformat()}"

    def _index(self) -> CacheIndex:
        path = self._cache_dir / INDEX_FILE
        if not path.is_file():
            return CacheIndex()
        return CacheIndex.model_validate_json(path.read_bytes())

    def _save_index(self, index: CacheIndex) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_dir / INDEX_FILE
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_text(index.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, path)

    def _video_path(self, meeting_id: str) -> Path:
        return self._cache_dir / f"{meeting_id}.mp4"

    def _ensure_downloaded(self, video: VideoInfo) -> CacheEntry:
        """The cache entry of ``video``, downloading it (once) if needed."""
        index = self._index()
        key = self._api_key(video)
        entry = index.entries.get(key)
        if entry is not None and self._video_path(entry.id).is_file():
            return entry
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        log.info(
            "descargando video",
            extra={"video": video.name, "mb": round(video.size_bytes / 1e6, 1)},
        )
        tmp_path = self._cache_dir / f"descarga-{os.getpid()}.mp4"
        checksum = self._download(video, tmp_path)
        entry = CacheEntry(
            id=video_id(checksum),
            sha256=checksum,
            name=video.name,
            size_bytes=video.size_bytes,
            modified=video.modified,
        )
        os.replace(tmp_path, self._video_path(entry.id))  # same content: same file
        index.entries[key] = entry
        self._save_index(index)
        return entry

    def _entry(self, meeting_id: str) -> CacheEntry:
        meeting_id = short_id(meeting_id)
        for entry in self._index().entries.values():
            if entry.id == meeting_id and self._video_path(entry.id).is_file():
                return entry
        raise MeetingNotFound(
            f"No hay un video descargado con ID {meeting_id!r}. La primera vez se ingiere "
            'por el nombre del video: qa ingest --modo web-videos --reunion "<nombre>" '
            "(qa videos muestra los nombres)."
        )

    # --- Public ---

    def known_id(self, video: VideoInfo) -> str | None:
        """The meeting ID of an already-downloaded video, or ``None``."""
        entry = self._index().entries.get(self._api_key(video))
        return entry.id if entry is not None else None

    def resolve(self, reference: str) -> str:
        """Meeting ID for a video name (downloading it once) or for a known ID."""
        if is_video_id(reference):
            return self._entry(reference).id
        videos = self.list_videos()
        matches = [v for v in videos if v.name == reference] or [
            v for v in videos if v.name.casefold() == reference.casefold()
        ]
        if not matches:
            names = ", ".join(repr(v.name) for v in videos) or "(ninguno)"
            raise MeetingNotFound(
                f"No hay un video llamado {reference!r} en el servicio. Disponibles: {names}."
            )
        return self._ensure_downloaded(matches[0]).id

    # --- MeetingSource ---

    def fetch(self, call_id: str) -> RawMeeting:
        entry = self._entry(call_id)
        header = read_mp4_header(self._video_path(entry.id))
        start = header.created or entry.modified
        if header.created is None:
            log.warning(
                "el MP4 no trae fecha de grabación: se usa la fecha de subida",
                extra={"video": entry.name},
            )
        end = start + timedelta(seconds=header.duration_s or 0)
        resource = f"conferenceRecords/{entry.id}"
        return RawMeeting(
            record=ConferenceRecord(
                name=resource, start_time=start, end_time=end, space=f"{SPACE}/{entry.name}"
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
        return self._entry(call_id).sha256

    def download_video(self, call_id: str, recording: Recording, destination: Path) -> None:
        source = self._video_path(self._entry(call_id).id)
        destination.unlink(missing_ok=True)
        try:
            os.link(source, destination)
        except OSError:
            # Another disk or a filesystem without hard links: copy.
            shutil.copyfile(source, destination)
