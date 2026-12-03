"""Interfaz ``FuenteDeReunion``: de dónde sale una reunión.

Decisión central de la ingesta (sección 8): hay dos implementaciones,
``FuenteSimulada`` (fixtures) y ``FuenteMeet`` (API real, fase 6). Ambas
devuelven exactamente los mismos tipos, los de ``modelos_meet.py``. Quien usa
una fuente (el pipeline) no sabe ni le importa cuál recibió.

La fuente solo **lee**: obtiene datos y, si se le pide, entrega el video en
una ruta. Decidir qué copiar, cuándo y cómo mantener la idempotencia es
responsabilidad del paso de ingesta en ``pipeline.py``. Así la lógica de
RF-03 se escribe una vez y sirve para los dos modos.

Llamada vs. reunión
-------------------
Para Google, una llamada (``conferenceRecord``) puede tener varias
grabaciones si alguien detiene y reanuda la grabación. **Para este sistema,
cada grabación es una reunión**: tiene su propio video, su línea de tiempo
desde 00:00:00 y sus historias. ``dividir_por_grabacion`` hace esa
conversión, de forma determinista y sin importar el modo.
"""

import re
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from qa_stories.domain.models import ScreenEvent
from qa_stories.ingestion.meet_models import (
    ConferenceRecord,
    ListParticipantsResponse,
    ListRecordingsResponse,
    ListTranscriptEntriesResponse,
    Recording,
)

# El ID corto se usa como nombre de carpeta; se restringe para que un ID
# malicioso o mal escrito (por ejemplo "../../etc") no salga de data/.
_SHORT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_RESOURCE_PREFIX = "conferenceRecords/"

# Nombres de archivo de una reunión. Son los mismos en fixtures/ y en data/,
# y los comparten las dos fuentes: por eso viven en la interfaz.
CONFERENCE_RECORD_FILE = "conference_record.json"
PARTICIPANTS_FILE = "participants.json"
RECORDINGS_FILE = "recordings.json"
TRANSCRIPT_FILE = "transcript_entries.json"
FRAMES_FILE = "frames.json"
VIDEO_FILE = "video.mp4"

_frames_json = TypeAdapter(list[ScreenEvent])


class MeetingNotFound(LookupError):
    """La fuente no tiene una reunión con ese ID."""


class InvalidMeetingId(ValueError):
    """El ID no tiene un formato seguro para usarlo como nombre de carpeta."""


def short_id(meeting_id: str) -> str:
    """``conferenceRecords/abc-123`` → ``abc-123``; ``sim-2611`` → ``sim-2611``.

    La API identifica la reunión con un nombre de recurso; en disco y en la CLI
    usamos solo el último segmento. Cualquier otra forma (rutas, ``..``,
    espacios) se rechaza en lugar de "arreglarse".
    """
    short = meeting_id.strip().rstrip("/").removeprefix(_RESOURCE_PREFIX)
    if not _SHORT_ID_PATTERN.fullmatch(short):
        raise InvalidMeetingId(f"ID de reunión inválido: {meeting_id!r}")
    return short


class RawMeeting(BaseModel):
    """Lo que la fuente sabe de una llamada (o de una de sus grabaciones), tal
    como lo entrega la API.

    ``frames`` solo viene lleno cuando la fuente ya trae las descripciones de
    pantalla (modo simulado, RF-04). En modo real va vacío y el
    preprocesamiento las genera con ffmpeg y visión. El preprocesamiento no
    pregunta el modo: solo mira si ya hay descripciones.
    """

    model_config = ConfigDict(frozen=True)

    record: ConferenceRecord
    participants: ListParticipantsResponse
    recordings: ListRecordingsResponse
    transcript_entries: ListTranscriptEntriesResponse
    frames: list[ScreenEvent] | None = None


def read_meeting_folder(folder: Path) -> RawMeeting:
    """Lee una carpeta con los archivos de una reunión en formato de la API.

    Sirve igual para ``fixtures/meetings/<id>/`` (la fuente simulada) que para
    ``data/meetings/<id>/`` (lo ya ingerido), porque ambas tienen la misma
    forma. Valida todo con los modelos de la API: un archivo inválido falla aquí.
    """
    if not (folder / CONFERENCE_RECORD_FILE).is_file():
        raise MeetingNotFound(f"No hay una reunión en {folder}")

    def read(name: str) -> str:
        return (folder / name).read_text(encoding="utf-8")

    frames_path = folder / FRAMES_FILE
    return RawMeeting(
        record=ConferenceRecord.model_validate_json(read(CONFERENCE_RECORD_FILE)),
        participants=ListParticipantsResponse.model_validate_json(read(PARTICIPANTS_FILE)),
        recordings=ListRecordingsResponse.model_validate_json(read(RECORDINGS_FILE)),
        transcript_entries=ListTranscriptEntriesResponse.model_validate_json(read(TRANSCRIPT_FILE)),
        frames=_frames_json.validate_json(read(FRAMES_FILE)) if frames_path.is_file() else None,
    )


# --- Una reunión por grabación ------------------------------------------------------


class RecordingMeeting(BaseModel):
    """Una grabación convertida en reunión. ``datos.grabaciones`` tiene una sola."""

    model_config = ConfigDict(frozen=True)

    meeting_id: str
    data: RawMeeting

    @property
    def recording(self) -> Recording:
        return self.data.recordings.recordings[0]


class SkippedRecording(BaseModel):
    meeting_id: str
    reason: str


class RecordingSplit(BaseModel):
    """Resultado de ``dividir_por_grabacion``."""

    meetings: list[RecordingMeeting]
    skipped: list[SkippedRecording]
    # Entradas del transcript que no caen en ninguna grabación lista: no hay
    # video al cual citarlas, así que no entran a ninguna reunión.
    entries_outside_recordings: int


def sort_recordings(recordings: list[Recording]) -> list[Recording]:
    return sorted(recordings, key=lambda g: g.start_time)


def recording_id(call_id: str, position: int) -> str:
    """La primera grabación conserva el ID de la llamada; las demás llevan sufijo.

    Así el ID de una reunión no cambia si después aparece otra grabación, y en
    el caso normal (una grabación) el ID es simplemente el de la llamada.
    """
    return call_id if position == 1 else f"{call_id}-rec-{position}"


def split_by_recording(call_id: str, call: RawMeeting) -> RecordingSplit:
    """Convierte una llamada en una reunión por cada grabación lista.

    - Las grabaciones se numeran por hora de inicio, incluidas las que aún no
      están listas, para que la numeración sea estable entre ejecuciones.
    - Una grabación sin archivo generado (``state != FILE_GENERATED``) o sin
      ``endTime`` se omite y se informa: se ingerirá cuando esté lista.
    - Cada entrada del transcript va a la grabación cuyo rango
      ``[inicio, fin)`` contiene su ``startTime``.
    - ``frames`` (solo existe en modo simulado) describe el video de la
      primera grabación, así que se asigna solo a ella.
    """
    short = short_id(call_id)
    entries = call.transcript_entries.transcript_entries
    # Nombres de las entradas que cayeron en alguna grabación. Es un conjunto para
    # no contar dos veces una entrada si dos grabaciones se solapan.
    assigned: set[str] = set()
    meetings: list[RecordingMeeting] = []
    skipped: list[SkippedRecording] = []

    for position, recording in enumerate(sort_recordings(call.recordings.recordings), start=1):
        meeting_id = recording_id(short, position)
        if recording.state != "FILE_GENERATED" or recording.end_time is None:
            skipped.append(
                SkippedRecording(
                    meeting_id=meeting_id,
                    reason=f"la grabación aún no está lista (estado {recording.state})",
                )
            )
            continue
        own = [e for e in entries if recording.start_time <= e.start_time < recording.end_time]
        assigned.update(e.name for e in own)
        meetings.append(
            RecordingMeeting(
                meeting_id=meeting_id,
                data=call.model_copy(
                    update={
                        "recordings": ListRecordingsResponse(recordings=[recording]),
                        "transcript_entries": ListTranscriptEntriesResponse(transcript_entries=own),
                        "frames": call.frames if position == 1 else None,
                    }
                ),
            )
        )

    return RecordingSplit(
        meetings=meetings,
        skipped=skipped,
        entries_outside_recordings=sum(1 for e in entries if e.name not in assigned),
    )


# --- Interfaz -------------------------------------------------------------------------


class MeetingSource(ABC):
    """Contrato de cualquier fuente de reuniones."""

    @abstractmethod
    def fetch(self, call_id: str) -> RawMeeting:
        """Devuelve metadatos, participantes, grabaciones y transcript de la llamada.

        Lanza ``ReunionNoEncontrada`` si la llamada no existe.
        """

    @abstractmethod
    def video_fingerprint(self, call_id: str, recording: Recording) -> str | None:
        """Identificador barato del contenido del video, o ``None`` si no hay video.

        Sirve para saber si hay que volver a descargarlo sin descargarlo
        (RF-03). En modo simulado es el SHA-256 del archivo; en modo real será
        el checksum que reporta Drive.
        """

    @abstractmethod
    def download_video(self, call_id: str, recording: Recording, destination: Path) -> None:
        """Deja el video de ``grabacion`` en ``destino``."""
