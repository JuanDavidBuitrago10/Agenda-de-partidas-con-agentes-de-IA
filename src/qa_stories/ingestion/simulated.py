"""Fuente simulada: lee una llamada desde ``fixtures/meetings/<id>/`` (RF-01).

Los fixtures tienen la forma exacta de las respuestas de la Meet REST API, así
que se validan con los mismos modelos que usará ``FuenteMeet``. Si un fixture
no valida, falla aquí: un fixture inválido simularía una API que no existe.

Limitación del modo simulado: el MP4 opcional (``video.mp4``) y ``frames.json``
corresponden a la primera grabación de la llamada.
"""

import hashlib
import shutil
from pathlib import Path

from qa_stories.ingestion.base import (
    VIDEO_FILE,
    MeetingNotFound,
    MeetingSource,
    RawMeeting,
    read_meeting_folder,
    short_id,
    sort_recordings,
)
from qa_stories.ingestion.meet_models import Recording


class SimulatedSource(MeetingSource):
    def __init__(self, fixtures_dir: Path) -> None:
        self._fixtures_dir = fixtures_dir

    def fetch(self, call_id: str) -> RawMeeting:
        folder = self._fixtures_dir / short_id(call_id)
        try:
            return read_meeting_folder(folder)
        except MeetingNotFound as error:
            raise MeetingNotFound(
                f"No hay fixtures para la reunión {call_id!r} en {self._fixtures_dir}"
            ) from error

    def _video_path(self, call_id: str, recording: Recording) -> Path | None:
        recordings = sort_recordings(self.fetch(call_id).recordings.recordings)
        if not recordings or recordings[0].name != recording.name:
            return None
        path = self._fixtures_dir / short_id(call_id) / VIDEO_FILE
        return path if path.is_file() else None

    def video_fingerprint(self, call_id: str, recording: Recording) -> str | None:
        path = self._video_path(call_id, recording)
        if path is None:
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def download_video(self, call_id: str, recording: Recording, destination: Path) -> None:
        path = self._video_path(call_id, recording)
        if path is None:
            raise MeetingNotFound(f"La grabación {recording.name!r} no tiene video en los fixtures")
        shutil.copyfile(path, destination)
