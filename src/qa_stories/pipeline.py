"""Pipeline fijo: ingesta → preprocesamiento → estructurador → base de datos.

Decisión de arquitectura: **no hay agente orquestador**. El orden de los pasos
está escrito aquí, en código, y no lo decide un modelo. Cada paso es una
función que recibe lo que necesita y ejecuta sus efectos (escribir en disco,
en la base). Los agentes, cuando lleguen, se llaman desde aquí y solo
devuelven datos.

Pasos implementados: ingesta (fase 1), preprocesamiento (fase 2),
estructurador (fase 3) y persistencia (fase 4).

Estado por reunión (RF-03)
--------------------------
Cada reunión tiene ``data/meetings/<id>/state.json`` con la huella
(SHA-256) de cada archivo copiado y cuándo terminó cada paso. Con eso:

- una segunda ingesta compara huellas y, si nada cambió, no escribe nada;
- si alguien borra o altera un archivo en ``data/``, se detecta y se repone;
- los pasos de las fases siguientes registran su avance en el mismo archivo.
"""

import hashlib
import logging
import os
import subprocess
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, TypeAdapter

from qa_stories.agents import structurer as structurer_agent
from qa_stories.agents.client import LlmUsage
from qa_stories.agents.specialists import ClipPhrase, ClipTranscript, SpecialistError
from qa_stories.domain.models import (
    KnownStory,
    ScreenEvent,
    Timeline,
    VoiceEvent,
    seconds_to_time,
)
from qa_stories.domain.validation import ValidationResult, validate_output
from qa_stories.ingestion.base import (
    CONFERENCE_RECORD_FILE,
    FRAMES_FILE,
    PARTICIPANTS_FILE,
    RECORDINGS_FILE,
    TRANSCRIPT_FILE,
    VIDEO_FILE,
    InvalidMeetingId,
    MeetingNotFound,
    MeetingSource,
    RawMeeting,
    RecordingMeeting,
    SkippedRecording,
    read_meeting_folder,
    short_id,
    split_by_recording,
)
from qa_stories.logs import meeting_context
from qa_stories.persistence import repositories
from qa_stories.persistence.embeddings import EmbeddingGenerator
from qa_stories.persistence.repositories import DbConnection, MeetingRow, SaveSummary
from qa_stories.preprocessing.api_transcription import ApiTranscriber, TranscriptionError
from qa_stories.preprocessing.audio import (
    AUDIO_DIR,
    AUDIO_FILE,
    EXTENSION,
    BlockLimits,
    prepare_audio,
)
from qa_stories.preprocessing.frames import ExtractedFrame, FrameExtractor
from qa_stories.preprocessing.screen_ocr import READER_VERSION, describe_frames, screen_events
from qa_stories.preprocessing.speakers import (
    NameReader,
    SpeakerSpan,
    assign_speakers,
    detect_speakers,
)
from qa_stories.preprocessing.timeline import UNKNOWN_SPEAKER, build_timeline
from qa_stories.preprocessing.transcription import Transcriber, transcribe_blocks
from qa_stories.preprocessing.vision import FrameDescriber

log = logging.getLogger(__name__)

STATE_FILE = "state.json"
_frames_json = TypeAdapter(list[ScreenEvent])


# --- Estado por reunión ----------------------------------------------------------


class MeetingState(BaseModel):
    """Contenido de ``state.json``: qué se procesó ya de una reunión."""

    meeting_id: str
    # nombre de archivo → huella del contenido copiado
    files: dict[str, str] = Field(default_factory=dict)
    # nombre del paso ("ingesta", luego "preprocesamiento", ...) → cuándo terminó
    steps: dict[str, datetime] = Field(default_factory=dict)


def meeting_folder(data_dir: Path, meeting_id: str) -> Path:
    return data_dir / "meetings" / short_id(meeting_id)


def read_state(folder: Path, meeting_id: str) -> MeetingState:
    path = folder / STATE_FILE
    if path.is_file():
        return MeetingState.model_validate_json(path.read_text(encoding="utf-8"))
    return MeetingState(meeting_id=meeting_id)


def _write_atomic(path: Path, content: bytes) -> None:
    """Escribe en un temporal y lo renombra: nunca queda un archivo a medias."""
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(content)
    os.replace(tmp_path, path)


def _save_state(folder: Path, state: MeetingState) -> None:
    _write_atomic(folder / STATE_FILE, state.model_dump_json(indent=2).encode())


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


# --- Paso 1: ingesta (RF-01, RF-03) ------------------------------------------------


class IngestResult(BaseModel):
    """Resultado para una reunión (una grabación)."""

    meeting_id: str
    folder: Path
    files_written: list[str]

    @property
    def unchanged(self) -> bool:
        return not self.files_written


class CallIngestResult(BaseModel):
    """Resultado de ingerir una llamada: una entrada por grabación lista."""

    call_id: str
    meetings: list[IngestResult]
    skipped: list[SkippedRecording]
    entries_outside_recordings: int

    @property
    def unchanged(self) -> bool:
        return all(r.unchanged for r in self.meetings)


def _serialize(meeting: RawMeeting) -> dict[str, bytes]:
    """Cada respuesta de la API se guarda en su propio archivo, con el mismo nombre
    que en los fixtures. ``by_alias`` conserva el camelCase de Google, así que la
    copia en ``data/`` tiene la misma forma que la respuesta original."""

    def json_api(model: BaseModel) -> bytes:
        return model.model_dump_json(by_alias=True, exclude_none=True, indent=2).encode()

    files = {
        CONFERENCE_RECORD_FILE: json_api(meeting.record),
        PARTICIPANTS_FILE: json_api(meeting.participants),
        RECORDINGS_FILE: json_api(meeting.recordings),
        TRANSCRIPT_FILE: json_api(meeting.transcript_entries),
    }
    if meeting.frames is not None:
        files[FRAMES_FILE] = _frames_json.dump_json(meeting.frames, indent=2)
    return files


def ingest(source: MeetingSource, call_id: str, data_dir: Path) -> CallIngestResult:
    """Ingiere una llamada: una carpeta ``data/meetings/<id>/`` por grabación.

    No sabe si la fuente es simulada o real: solo usa la interfaz.
    """
    short = short_id(call_id)
    with meeting_context(short):
        log.info("ingesta de la llamada iniciada")
        split = split_by_recording(short, source.fetch(call_id))
        for skipped_item in split.skipped:
            log.warning(
                "grabación omitida",
                extra={"skipped_meeting": skipped_item.meeting_id, "reason": skipped_item.reason},
            )
        if split.entries_outside_recordings:
            log.warning(
                "entradas del transcript fuera de toda grabación",
                extra={"count": split.entries_outside_recordings},
            )

    results = [_ingest_recording(source, call_id, meeting, data_dir) for meeting in split.meetings]
    return CallIngestResult(
        call_id=short,
        meetings=results,
        skipped=split.skipped,
        entries_outside_recordings=split.entries_outside_recordings,
    )


def _ingest_recording(
    source: MeetingSource, call_id: str, meeting: RecordingMeeting, data_dir: Path
) -> IngestResult:
    """Copia una reunión (una grabación) a su carpeta de forma idempotente."""
    with meeting_context(meeting.meeting_id):
        folder = meeting_folder(data_dir, meeting.meeting_id)
        folder.mkdir(parents=True, exist_ok=True)
        state = read_state(folder, meeting.meeting_id)
        written: list[str] = []

        # JSON: se compara contra lo que hay en disco, no solo contra el estado,
        # para reponer archivos borrados o modificados a mano.
        for name, content in _serialize(meeting.data).items():
            fingerprint = _sha256(content)
            path = folder / name
            if path.is_file() and _sha256(path.read_bytes()) == fingerprint:
                state.files[name] = fingerprint
                continue
            _write_atomic(path, content)
            state.files[name] = fingerprint
            written.append(name)

        # Video: puede pesar cientos de MB, así que no se rehashea; se confía en
        # la huella que reporta la fuente y en que el archivo siga ahí.
        video_fingerprint = source.video_fingerprint(call_id, meeting.recording)
        video_path = folder / VIDEO_FILE
        if video_fingerprint is not None and not (
            state.files.get(VIDEO_FILE) == video_fingerprint and video_path.is_file()
        ):
            tmp_path = video_path.with_name(video_path.name + ".tmp")
            source.download_video(call_id, meeting.recording, tmp_path)
            os.replace(tmp_path, video_path)
            state.files[VIDEO_FILE] = video_fingerprint
            written.append(VIDEO_FILE)

        if written:
            state.steps["ingesta"] = datetime.now(UTC)
            _save_state(folder, state)
            log.info("ingesta terminada", extra={"files_written": written})
        else:
            log.info("ingesta sin cambios")

        return IngestResult(meeting_id=meeting.meeting_id, folder=folder, files_written=written)


# --- Paso 2: preprocesamiento (RF-04 a RF-06) -----------------------------------------

TIMELINE_FILE = "timeline.json"


class PreprocessingUnavailable(RuntimeError):
    """Hace falta transcribir el video, pero no hay transcriptor configurado."""


class PreprocessingResult(BaseModel):
    meeting_id: str
    path: Path
    voice_events: int
    screen_events: int
    unchanged: bool

    @property
    def events(self) -> int:
        return self.voice_events + self.screen_events


def _screen_events(
    meeting: RawMeeting,
    folder: Path,
    extractor: FrameExtractor | None,
    describer: FrameDescriber | None,
    force: bool = False,
) -> list[ScreenEvent]:
    """Decide de dónde salen las descripciones de pantalla.

    1. Si la reunión ya trae ``frames.json`` (modo simulado), se usan tal cual
       y no se llama a ffmpeg ni a visión (RF-04).
    2. Si hay video, se extraen frames y se describen (fase 6).
    3. Si no hay ni lo uno ni lo otro, la línea de tiempo solo tendrá voz.

    No pregunta el modo: mira qué datos hay.
    """
    if meeting.frames is not None:
        return meeting.frames
    video = folder / VIDEO_FILE
    if not video.is_file():
        log.warning("reunión sin video ni frames: la línea de tiempo solo tendrá voz")
        return []
    if extractor is None or describer is None:
        # Antes esto era un error. Desde que la voz puede salir del audio del
        # video, una reunión con solo el MP4 ya tiene una línea de tiempo útil:
        # se arma con la voz y la pantalla llega cuando exista el extractor.
        log.warning(
            "la reunión tiene video pero no frames.json ni extractor de frames: "
            "la línea de tiempo no tendrá eventos de pantalla"
        )
        return []
    fingerprint = _file_fingerprint(video)
    path = folder / SCREEN_FILE
    events: list[ScreenEvent] | None = None
    if path.is_file() and not force:
        saved = ScreenDetection.model_validate_json(path.read_bytes())
        same_video = saved.video_fingerprint == fingerprint
        same_rules = saved.reader_version == READER_VERSION
        if same_video and same_rules and saved.describer == describer.name:
            log.info("pantallas reutilizadas", extra={"events": len(saved.events)})
            return saved.events
        frames = [ExtractedFrame(t=e.t, frame=e.frame) for e in saved.events]
        if same_video and same_rules and all((folder / f.frame).is_file() for f in frames):
            # Only the reader changed (OCR → vision, or another vision model): the
            # frames on disk are the same, so they are described again, not extracted.
            log.info(
                "cambió el lector de pantalla: se vuelven a describir las capturas",
                extra={"before": saved.describer, "after": describer.name},
            )
            events = describe_frames(frames, folder, describer)
        elif same_video:
            log.info("las reglas de lectura de pantalla cambiaron: se vuelven a leer")
    if events is None:
        events = screen_events(video, folder, extractor, describer)
    content = ScreenDetection(
        video_fingerprint=fingerprint,
        reader_version=READER_VERSION,
        describer=describer.name,
        events=events,
    ).model_dump_json(indent=2)
    _write_atomic(path, content.encode())
    return events


# Screens read from the video, saved so they are not read again for the same video.
SCREEN_FILE = "screens.json"


class ScreenDetection(BaseModel):
    """Contents of ``screens.json``."""

    video_fingerprint: str
    # Files written before the field existed read as 1 and are read again.
    reader_version: int = 1
    # How the frames were described ("ocr", "vision:<model>"). Older files: OCR.
    describer: str = "ocr"
    events: list[ScreenEvent]


# Voz transcrita del video, guardada para no volver a transcribir (lo caro del
# preprocesamiento) si el video y el modelo no cambiaron.
TRANSCRIPTION_FILE = "transcription.json"


class Transcription(BaseModel):
    """Contenido de ``transcription.json``."""

    video_fingerprint: str
    model: str
    events: list[VoiceEvent]


def _file_fingerprint(path: Path) -> str:
    """SHA-256 por partes: un video de una hora no se carga entero en memoria."""
    fingerprint = hashlib.sha256()
    with path.open("rb") as file_name:
        while part := file_name.read(1024 * 1024):
            fingerprint.update(part)
    return fingerprint.hexdigest()


def _voice_events(
    meeting_id: str,
    meeting: RawMeeting,
    folder: Path,
    transcriber: Transcriber | None,
    limits: BlockLimits | None,
    speaker_reader: NameReader | None = None,
    force: bool = False,
) -> list[VoiceEvent] | None:
    """Decide de dónde sale la voz. ``None`` significa "del transcript de Meet".

    1. Si la reunión trae transcript de Meet con entradas, se usa ese: tiene
       los nombres de quien habla, que Whisper no conoce.
    2. Si no lo trae pero hay video, se transcribe el audio del video, en
       bloques si es largo o pesado. El resultado queda en
       ``transcription.json`` y se reutiliza mientras el video y el modelo
       sean los mismos.
    3. Si no hay ni lo uno ni lo otro, la línea de tiempo no tendrá voz.

    With ``speaker_reader``, transcribed phrases get the name shown in the Meet
    speaker panel (``_speakers``).
    """
    if meeting.transcript_entries.transcript_entries:
        return None
    video = folder / VIDEO_FILE
    if not video.is_file():
        log.warning("reunión sin transcript ni video: la línea de tiempo no tendrá voz")
        return None
    if transcriber is None or limits is None:
        raise PreprocessingUnavailable(
            "La reunión no trae transcript de Meet y hay que transcribir el video, pero no "
            "hay transcriptor configurado. Define QA_MODELO_TRANSCRIPCION en el .env "
            "(por ejemplo, small)."
        )

    fingerprint = _file_fingerprint(video)
    path = folder / TRANSCRIPTION_FILE
    if path.is_file() and not force:
        saved = Transcription.model_validate_json(path.read_bytes())
        if saved.video_fingerprint == fingerprint and saved.model == transcriber.model:
            log.info("transcripción reutilizada", extra={"events": len(saved.events)})
            return _with_speakers(
                saved.events, meeting_id, folder, fingerprint, speaker_reader, force
            )

    blocks = prepare_audio(video, folder, limits)
    events = transcribe_blocks(blocks, transcriber)
    content = Transcription(
        video_fingerprint=fingerprint, model=transcriber.model, events=events
    ).model_dump_json(indent=2)
    _write_atomic(path, content.encode())
    state = read_state(folder, meeting_id)
    state.files[TRANSCRIPTION_FILE] = _sha256(content.encode())
    state.steps["transcripcion"] = datetime.now(UTC)
    _save_state(folder, state)
    return _with_speakers(events, meeting_id, folder, fingerprint, speaker_reader, force)


# Who spoke, read from the video, saved so it is not read again for the same video.
SPEAKERS_FILE = "speakers.json"


class SpeakerDetection(BaseModel):
    """Contents of ``speakers.json``."""

    video_fingerprint: str
    spans: list[SpeakerSpan]


def _with_speakers(
    events: list[VoiceEvent],
    meeting_id: str,
    folder: Path,
    fingerprint: str,
    reader: NameReader | None,
    force: bool = False,
) -> list[VoiceEvent]:
    """Assigns speakers from the Meet panel, reusing ``speakers.json`` when valid."""
    if reader is None:
        return events
    path = folder / SPEAKERS_FILE
    spans: list[SpeakerSpan] | None = None
    if path.is_file() and not force:
        saved = SpeakerDetection.model_validate_json(path.read_bytes())
        if saved.video_fingerprint == fingerprint:
            spans = saved.spans
    if spans is None:
        try:
            spans = detect_speakers(folder / VIDEO_FILE, reader)
        except Exception as error:  # an enhancement: never blocks the timeline
            log.warning(
                "no se pudo leer quién habla; las frases quedan con hablante desconocido",
                extra={"error": str(error)},
            )
            return events
        content = SpeakerDetection(video_fingerprint=fingerprint, spans=spans).model_dump_json(
            indent=2
        )
        _write_atomic(path, content.encode())
        state = read_state(folder, meeting_id)
        state.files[SPEAKERS_FILE] = _sha256(content.encode())
        state.steps["hablantes"] = datetime.now(UTC)
        _save_state(folder, state)
    return assign_speakers(events, spans)


def preprocess(
    meeting_id: str,
    data_dir: Path,
    time_zone: ZoneInfo,
    extractor: FrameExtractor | None = None,
    describer: FrameDescriber | None = None,
    transcriber: Transcriber | None = None,
    limits: BlockLimits | None = None,
    speaker_reader: NameReader | None = None,
    force: bool = False,
) -> PreprocessingResult:
    """Construye la línea de tiempo de una reunión ya ingerida y la guarda en disco.

    ``transcriptor`` y ``limites`` solo se usan si la reunión no trae
    transcript de Meet y hay que sacar la voz del video (ver ``_eventos_voz``).
    Guardarla en la tabla ``eventos`` (RF-06) le toca a ``registrar_eventos``.

    ``force`` ignores ``transcription.json``, ``speakers.json`` and
    ``screens.json``: they are only checked against the video, so a better
    model (Whisper or OCR) on the same video would otherwise be reused.
    """
    short = short_id(meeting_id)
    with meeting_context(short):
        folder = meeting_folder(data_dir, short)
        try:
            meeting = read_meeting_folder(folder)
        except MeetingNotFound as error:
            raise MeetingNotFound(
                f"La reunión {short!r} no está ingerida en {data_dir}. Corre primero qa ingest."
            ) from error

        if force:
            log.info("preprocesamiento forzado: se ignoran transcripción, hablantes y pantallas")
        voice = _voice_events(short, meeting, folder, transcriber, limits, speaker_reader, force)
        screen = _screen_events(meeting, folder, extractor, describer, force)
        timeline = build_timeline(short, meeting, screen, time_zone, voice)

        content = timeline.model_dump_json(indent=2).encode()
        path = folder / TIMELINE_FILE
        unchanged = path.is_file() and path.read_bytes() == content
        if not unchanged:
            _write_atomic(path, content)
            state = read_state(folder, short)
            state.files[TIMELINE_FILE] = _sha256(content)
            state.steps["preprocesamiento"] = datetime.now(UTC)
            _save_state(folder, state)

        n_voice = sum(1 for e in timeline.events if e.type == "voice")
        result = PreprocessingResult(
            meeting_id=short,
            path=path,
            voice_events=n_voice,
            screen_events=len(timeline.events) - n_voice,
            unchanged=unchanged,
        )
        log.info(
            "línea de tiempo lista",
            extra={"events": result.events, "unchanged": unchanged},
        )
        return result


# --- Paso 3: estructurador (RF-07, RF-08) -----------------------------------------------

STRUCTURE_FILE = "structure.json"


class StructuringResult(BaseModel):
    """Salida del agente ya validada, más lo que costó obtenerla."""

    meeting_id: str
    validation: ValidationResult
    attempts: int
    usage: list[LlmUsage]


def read_timeline(data_dir: Path, meeting_id: str) -> Timeline:
    short = short_id(meeting_id)
    path = meeting_folder(data_dir, short) / TIMELINE_FILE
    if not path.is_file():
        raise MeetingNotFound(
            f"La reunión {short!r} no tiene línea de tiempo. Corre primero qa preprocesar."
        )
    return Timeline.model_validate_json(path.read_text(encoding="utf-8"))


def structure(
    meeting_id: str,
    data_dir: Path,
    model: BaseChatModel,
    max_attempts: int,
    max_llm_retries: int = 0,
    known_stories: list[KnownStory] | None = None,
) -> StructuringResult:
    """Llama al agente estructurador, valida su salida y la deja en disco.

    El resultado validado queda en ``data/meetings/<id>/structure.json``;
    **no toca la base**. Guardar en Postgres es el paso 4 (``qa guardar``), que
    lee ese archivo. Separarlos permite revisar lo que propone el agente antes
    de que entre a la base, y reintentar ``qa guardar`` sin volver a pagar el
    modelo. Quien escribe el archivo es este código, no el agente.
    """
    short = short_id(meeting_id)
    with meeting_context(short):
        timeline = read_timeline(data_dir, short)
        # El agente decide (devuelve JSON) ...
        raw = structurer_agent.structure(
            timeline, model, max_attempts, max_llm_retries, known_stories
        )
        # ... y el código verifica (RF-08).
        validation = validate_output(
            raw.json_text, timeline, frozenset(s.story_id for s in known_stories or [])
        )

        for rejection in validation.rejected:
            log.warning("registro rechazado", extra={"rejection": rejection.model_dump()})
        log.info(
            "estructuración terminada",
            extra={
                "stories": [v.record.story_id for v in validation.valid],
                "in_review": validation.in_review,
                "rejected": len(validation.rejected),
                "attempts": raw.attempts,
                "input_tokens": sum(c.input_tokens for c in raw.usage),
                "output_tokens": sum(c.output_tokens for c in raw.usage),
            },
        )
        result = StructuringResult(
            meeting_id=short,
            validation=validation,
            attempts=raw.attempts,
            usage=raw.usage,
        )
        folder = meeting_folder(data_dir, short)
        content = result.model_dump_json(indent=2).encode()
        _write_atomic(folder / STRUCTURE_FILE, content)
        state = read_state(folder, short)
        state.files[STRUCTURE_FILE] = _sha256(content)
        state.steps["estructuracion"] = datetime.now(UTC)
        _save_state(folder, state)
        return result


# --- Paso 4: persistencia (RF-06, RF-09) ---------------------------------------------------


def meeting_participants(registered: list[str], timeline: Timeline) -> list[str]:
    """Who attended: Meet's participant list or, when there is none, who spoke.

    A web-videos recording has no participant list, but the speaker panel (OCR)
    names who spoke. Meet's list wins when it exists: it includes people who never
    spoke, and an OCR'd name may differ slightly from the registered one.
    """
    if registered:
        return sorted(set(registered))
    return sorted(
        {
            e.speaker
            for e in timeline.events
            if isinstance(e, VoiceEvent) and e.speaker != UNKNOWN_SPEAKER
        }
    )


def meeting_row(data_dir: Path, meeting_id: str, timeline: Timeline) -> MeetingRow:
    """Fila de ``reuniones`` a partir de lo ingerido. Rutas relativas a ``data/``."""
    short = short_id(meeting_id)
    folder = meeting_folder(data_dir, short)
    raw = read_meeting_folder(folder)
    relative = Path("meetings") / short
    return MeetingRow(
        id=short,
        meeting_date=timeline.meeting_date,
        participants=meeting_participants(
            [p.visible_name for p in raw.participants.participants], timeline
        ),
        video_path=(relative / VIDEO_FILE).as_posix() if (folder / VIDEO_FILE).is_file() else None,
        transcript_path=(relative / TRANSCRIPT_FILE).as_posix(),
    )


def register_events(meeting_id: str, data_dir: Path, connection: DbConnection) -> int:
    """RF-06: la línea de tiempo entra a la tabla ``eventos`` antes del agente."""
    short = short_id(meeting_id)
    with meeting_context(short):
        timeline = read_timeline(data_dir, short)
        repositories.save_events(connection, meeting_row(data_dir, short, timeline), timeline)
        log.info("eventos guardados en la base", extra={"events": len(timeline.events)})
        return len(timeline.events)


def read_structure(data_dir: Path, meeting_id: str) -> StructuringResult:
    short = short_id(meeting_id)
    path = meeting_folder(data_dir, short) / STRUCTURE_FILE
    if not path.is_file():
        raise MeetingNotFound(
            f"La reunión {short!r} no tiene estructura. Corre primero qa estructurar."
        )
    return StructuringResult.model_validate_json(path.read_text(encoding="utf-8"))


def save(
    meeting_id: str,
    data_dir: Path,
    connection: DbConnection,
    embeddings: EmbeddingGenerator,
) -> SaveSummary:
    """Persiste registros, eventos y fragmentos con embeddings (RF-09).

    Lee ``timeline.json`` y ``structure.json``: no llama a ningún agente.
    Reprocesar reemplaza todo lo de la reunión en una sola transacción.
    """
    short = short_id(meeting_id)
    with meeting_context(short):
        timeline = read_timeline(data_dir, short)
        structuring = read_structure(data_dir, short)
        validation = structuring.validation

        chunks = repositories.build_chunks(timeline, validation.valid, validation.unassigned)
        vectors = embeddings.generate([f.text for f in chunks])
        summary = repositories.save_meeting(
            connection,
            meeting_row(data_dir, short, timeline),
            timeline,
            validation.valid,
            chunks,
            vectors,
            embeddings.model,
        )

        folder = meeting_folder(data_dir, short)
        state = read_state(folder, short)
        state.steps["persistencia"] = datetime.now(UTC)
        _save_state(folder, state)
        log.info("reunión guardada en la base", extra={"summary": summary.model_dump()})
        return summary


# --- Original files for the QA agent's specialists (phase 5) ------------------------------


class LocalMeetingMedia:
    """``MeetingMedia`` over ``data/meetings/<id>/``: frames and audio, read-only.

    Lives here because this module knows the folder layout and may use ffmpeg and
    the transcriber; ``agents/`` only sees the protocol.
    """

    def __init__(self, data_dir: Path, transcriber_for: Callable[[str], ApiTranscriber]) -> None:
        self._data_dir = data_dir
        self._transcriber_for = transcriber_for

    def _folder(self, meeting_id: str) -> Path:
        try:
            return meeting_folder(self._data_dir, meeting_id).resolve()
        except InvalidMeetingId as error:
            raise SpecialistError(str(error)) from error

    def frame_bytes(self, meeting_id: str, frame: str) -> bytes:
        folder = self._folder(meeting_id)
        path = (folder / frame).resolve()
        # The frame path comes from the database; still, never read outside the meeting.
        if not path.is_relative_to(folder):
            raise SpecialistError(f"Ruta de captura fuera de la reunión: {frame}")
        if not path.is_file():
            raise FileNotFoundError(f"No está la captura {frame} de la reunión {meeting_id}.")
        return path.read_bytes()

    def transcribe_clip(
        self, meeting_id: str, start_s: int, end_s: int, model_id: str
    ) -> ClipTranscript:
        audio = self._folder(meeting_id) / AUDIO_DIR / AUDIO_FILE
        if not audio.is_file():
            raise FileNotFoundError(
                f"La reunión {meeting_id} no tiene audio extraído (corre qa preprocesar)."
            )
        transcriber = self._transcriber_for(model_id)
        with tempfile.TemporaryDirectory(prefix="qa-clip-") as tmp:
            clip = Path(tmp) / f"clip{EXTENSION}"
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-v", "error", "-y", "-ss", str(start_s), "-t",
                        str(end_s - start_s), "-i", str(audio), "-c", "copy", str(clip),
                    ],
                    check=True,
                )  # fmt: skip
            except (OSError, subprocess.CalledProcessError) as error:
                raise SpecialistError(f"No se pudo recortar el audio: {error}") from error
            try:
                segments = transcriber.transcribe(clip)
            except TranscriptionError as error:
                raise SpecialistError(str(error)) from error
        phrases = [
            ClipPhrase(t=seconds_to_time(start_s + int(seg.start_s)), text=seg.text)
            for seg in segments
            if seg.text.strip()
        ]
        return ClipTranscript(phrases=phrases, cost_usd=sum(transcriber.costs) or None)
