"""Fuente simulada: lee una reunión desde ``fixtures/reuniones/<id>/`` (RF-01).

Los fixtures tienen la forma exacta de las respuestas de la Meet REST API, así
que se validan con los mismos modelos que usará ``FuenteMeet``. Si un fixture
no valida, falla aquí: un fixture inválido simularía una API que no existe.
"""

import hashlib
import shutil
from pathlib import Path

from pydantic import TypeAdapter

from qa_historias.dominio.modelos import EventoPantalla
from qa_historias.ingesta.base import (
    ARCHIVO_FRAMES,
    ARCHIVO_GRABACIONES,
    ARCHIVO_PARTICIPANTES,
    ARCHIVO_REGISTRO,
    ARCHIVO_TRANSCRIPT,
    ARCHIVO_VIDEO,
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

_frames_json = TypeAdapter(list[EventoPantalla])


class FuenteSimulada(FuenteDeReunion):
    def __init__(self, dir_fixtures: Path) -> None:
        self._dir_fixtures = dir_fixtures

    def _carpeta(self, reunion_id: str) -> Path:
        carpeta = self._dir_fixtures / id_corto(reunion_id)
        if not (carpeta / ARCHIVO_REGISTRO).is_file():
            raise ReunionNoEncontrada(
                f"No hay fixtures para la reunión {reunion_id!r} en {self._dir_fixtures}"
            )
        return carpeta

    def obtener(self, reunion_id: str) -> ReunionCruda:
        carpeta = self._carpeta(reunion_id)

        def leer(nombre: str) -> str:
            return (carpeta / nombre).read_text(encoding="utf-8")

        ruta_frames = carpeta / ARCHIVO_FRAMES
        return ReunionCruda(
            registro=ConferenceRecord.model_validate_json(leer(ARCHIVO_REGISTRO)),
            participantes=ListParticipantsResponse.model_validate_json(leer(ARCHIVO_PARTICIPANTES)),
            grabaciones=ListRecordingsResponse.model_validate_json(leer(ARCHIVO_GRABACIONES)),
            entradas_transcript=ListTranscriptEntriesResponse.model_validate_json(
                leer(ARCHIVO_TRANSCRIPT)
            ),
            frames=_frames_json.validate_json(leer(ARCHIVO_FRAMES))
            if ruta_frames.is_file()
            else None,
        )

    def _ruta_video(self, reunion_id: str) -> Path | None:
        ruta = self._carpeta(reunion_id) / ARCHIVO_VIDEO
        return ruta if ruta.is_file() else None

    def huella_video(self, reunion_id: str, grabacion: Recording) -> str | None:
        # En los fixtures hay como mucho un video por reunión, sin importar la grabación.
        ruta = self._ruta_video(reunion_id)
        if ruta is None:
            return None
        return hashlib.sha256(ruta.read_bytes()).hexdigest()

    def descargar_video(self, reunion_id: str, grabacion: Recording, destino: Path) -> None:
        ruta = self._ruta_video(reunion_id)
        if ruta is None:
            raise ReunionNoEncontrada(f"La reunión {reunion_id!r} no tiene video en los fixtures")
        shutil.copyfile(ruta, destino)
