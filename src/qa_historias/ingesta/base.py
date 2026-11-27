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

_frames_json = TypeAdapter(list[EventoPantalla])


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
    """Lo que la fuente sabe de una llamada (o de una de sus grabaciones), tal
    como lo entrega la API.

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


def leer_carpeta_reunion(carpeta: Path) -> ReunionCruda:
    """Lee una carpeta con los archivos de una reunión en formato de la API.

    Sirve igual para ``fixtures/reuniones/<id>/`` (la fuente simulada) que para
    ``datos/reuniones/<id>/`` (lo ya ingerido), porque ambas tienen la misma
    forma. Valida todo con los modelos de la API: un archivo inválido falla aquí.
    """
    if not (carpeta / ARCHIVO_REGISTRO).is_file():
        raise ReunionNoEncontrada(f"No hay una reunión en {carpeta}")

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
        frames=_frames_json.validate_json(leer(ARCHIVO_FRAMES)) if ruta_frames.is_file() else None,
    )


# --- Una reunión por grabación ------------------------------------------------------


class ReunionDeGrabacion(BaseModel):
    """Una grabación convertida en reunión. ``datos.grabaciones`` tiene una sola."""

    model_config = ConfigDict(frozen=True)

    reunion_id: str
    datos: ReunionCruda

    @property
    def grabacion(self) -> Recording:
        return self.datos.grabaciones.recordings[0]


class GrabacionOmitida(BaseModel):
    reunion_id: str
    motivo: str


class Division(BaseModel):
    """Resultado de ``dividir_por_grabacion``."""

    reuniones: list[ReunionDeGrabacion]
    omitidas: list[GrabacionOmitida]
    # Entradas del transcript que no caen en ninguna grabación lista: no hay
    # video al cual citarlas, así que no entran a ninguna reunión.
    entradas_fuera_de_grabacion: int


def ordenar_grabaciones(grabaciones: list[Recording]) -> list[Recording]:
    return sorted(grabaciones, key=lambda g: g.start_time)


def id_de_grabacion(id_llamada: str, posicion: int) -> str:
    """La primera grabación conserva el ID de la llamada; las demás llevan sufijo.

    Así el ID de una reunión no cambia si después aparece otra grabación, y en
    el caso normal (una grabación) el ID es simplemente el de la llamada.
    """
    return id_llamada if posicion == 1 else f"{id_llamada}-rec-{posicion}"


def dividir_por_grabacion(id_llamada: str, llamada: ReunionCruda) -> Division:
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
    corto = id_corto(id_llamada)
    entradas = llamada.entradas_transcript.transcript_entries
    # Nombres de las entradas que cayeron en alguna grabación. Es un conjunto para
    # no contar dos veces una entrada si dos grabaciones se solapan.
    asignadas: set[str] = set()
    reuniones: list[ReunionDeGrabacion] = []
    omitidas: list[GrabacionOmitida] = []

    for posicion, grabacion in enumerate(
        ordenar_grabaciones(llamada.grabaciones.recordings), start=1
    ):
        reunion_id = id_de_grabacion(corto, posicion)
        if grabacion.state != "FILE_GENERATED" or grabacion.end_time is None:
            omitidas.append(
                GrabacionOmitida(
                    reunion_id=reunion_id,
                    motivo=f"la grabación aún no está lista (estado {grabacion.state})",
                )
            )
            continue
        propias = [e for e in entradas if grabacion.start_time <= e.start_time < grabacion.end_time]
        asignadas.update(e.name for e in propias)
        reuniones.append(
            ReunionDeGrabacion(
                reunion_id=reunion_id,
                datos=llamada.model_copy(
                    update={
                        "grabaciones": ListRecordingsResponse(recordings=[grabacion]),
                        "entradas_transcript": ListTranscriptEntriesResponse(
                            transcript_entries=propias
                        ),
                        "frames": llamada.frames if posicion == 1 else None,
                    }
                ),
            )
        )

    return Division(
        reuniones=reuniones,
        omitidas=omitidas,
        entradas_fuera_de_grabacion=sum(1 for e in entradas if e.name not in asignadas),
    )


# --- Interfaz -------------------------------------------------------------------------


class FuenteDeReunion(ABC):
    """Contrato de cualquier fuente de reuniones."""

    @abstractmethod
    def obtener(self, id_llamada: str) -> ReunionCruda:
        """Devuelve metadatos, participantes, grabaciones y transcript de la llamada.

        Lanza ``ReunionNoEncontrada`` si la llamada no existe.
        """

    @abstractmethod
    def huella_video(self, id_llamada: str, grabacion: Recording) -> str | None:
        """Identificador barato del contenido del video, o ``None`` si no hay video.

        Sirve para saber si hay que volver a descargarlo sin descargarlo
        (RF-03). En modo simulado es el SHA-256 del archivo; en modo real será
        el checksum que reporta Drive.
        """

    @abstractmethod
    def descargar_video(self, id_llamada: str, grabacion: Recording, destino: Path) -> None:
        """Deja el video de ``grabacion`` en ``destino``."""
