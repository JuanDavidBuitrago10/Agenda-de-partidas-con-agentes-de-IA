"""Interfaz ``FuenteDeReunion``: de dónde sale una reunión.

Decisión central de la ingesta (sección 8): hay dos implementaciones,
``FuenteSimulada`` (fixtures) y ``FuenteMeet`` (API real, fase 6). Ambas
devuelven exactamente los mismos tipos, los de ``modelos_meet.py``. Quien usa
una fuente (el pipeline) no sabe ni le importa cuál recibió.

La fuente solo **lee**: obtiene datos y, si se le pide, entrega el video en
una ruta. Decidir qué copiar, cuándo y cómo mantener la idempotencia es
responsabilidad del paso de ingesta en ``pipeline.py``. Así la lógica de
RF-03 se escribe una vez y sirve para los dos modos.
"""

import re
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from qa_historias.dominio.modelos import EventoPantalla
from qa_historias.ingesta.modelos_meet import (
    ConferenceRecord,
    ListParticipantsResponse,
    ListRecordingsResponse,
    ListTranscriptEntriesResponse,
    Recording,
)

# El ID corto se usa como nombre de carpeta; se restringe para que un ID
# malicioso o mal escrito (por ejemplo "../../etc") no salga de datos/.
_PATRON_ID_CORTO = re.compile(r"^[A-Za-z0-9_-]+$")
_PREFIJO_RECURSO = "conferenceRecords/"


# Nombres de archivo de una reunión. Son los mismos en fixtures/ y en datos/,
# y los comparten las dos fuentes: por eso viven en la interfaz.
ARCHIVO_REGISTRO = "conference_record.json"
ARCHIVO_PARTICIPANTES = "participants.json"
ARCHIVO_GRABACIONES = "recordings.json"
ARCHIVO_TRANSCRIPT = "transcript_entries.json"
ARCHIVO_FRAMES = "frames.json"
ARCHIVO_VIDEO = "video.mp4"


class ReunionNoEncontrada(LookupError):
    """La fuente no tiene una reunión con ese ID."""


class IdDeReunionInvalido(ValueError):
    """El ID no tiene un formato seguro para usarlo como nombre de carpeta."""


def id_corto(reunion_id: str) -> str:
    """``conferenceRecords/abc-123`` → ``abc-123``; ``sim-2611`` → ``sim-2611``.

    La API identifica la reunión con un nombre de recurso; en disco y en la CLI
    usamos solo el último segmento. Cualquier otra forma (rutas, ``..``,
    espacios) se rechaza en lugar de "arreglarse".
    """
    corto = reunion_id.strip().rstrip("/").removeprefix(_PREFIJO_RECURSO)
    if not _PATRON_ID_CORTO.fullmatch(corto):
        raise IdDeReunionInvalido(f"ID de reunión inválido: {reunion_id!r}")
    return corto


class ReunionCruda(BaseModel):
    """Todo lo que la fuente sabe de una reunión, tal como lo entrega la API.

    ``frames`` solo viene lleno cuando la fuente ya trae las descripciones de
    pantalla (modo simulado, RF-04). En modo real va vacío y el
    preprocesamiento las genera con ffmpeg y visión. El preprocesamiento no
    pregunta el modo: solo mira si ya hay descripciones.
    """

    model_config = ConfigDict(frozen=True)

    registro: ConferenceRecord
    participantes: ListParticipantsResponse
    grabaciones: ListRecordingsResponse
    entradas_transcript: ListTranscriptEntriesResponse
    frames: list[EventoPantalla] | None = None


class FuenteDeReunion(ABC):
    """Contrato de cualquier fuente de reuniones."""

    @abstractmethod
    def obtener(self, reunion_id: str) -> ReunionCruda:
        """Devuelve metadatos, participantes, grabaciones y transcript validados.

        Lanza ``ReunionNoEncontrada`` si la reunión no existe.
        """

    @abstractmethod
    def huella_video(self, reunion_id: str, grabacion: Recording) -> str | None:
        """Identificador barato del contenido del video, o ``None`` si no hay video.

        Sirve para saber si hay que volver a descargarlo sin descargarlo
        (RF-03). En modo simulado es el SHA-256 del archivo; en modo real será
        el checksum que reporta Drive.
        """

    @abstractmethod
    def descargar_video(self, reunion_id: str, grabacion: Recording, destino: Path) -> None:
        """Deja el video de ``grabacion`` en ``destino``."""
