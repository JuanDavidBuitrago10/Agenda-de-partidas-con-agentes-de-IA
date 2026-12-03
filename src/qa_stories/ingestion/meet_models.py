"""Forma de las respuestas de la Google Meet REST API (v2).

Por qué existe este archivo (no está en la sección 8):
RF-01 pide que los fixtures validen contra "los mismos modelos que las
respuestas reales". Esos modelos describen el formato de Google, no el
dominio, así que viven en la capa de ingesta y no en ``dominio/modelos.py``.
Así, si Google cambia su API, solo cambia este archivo y el adaptador.

Decisiones:

- Los nombres de campo en Python van en snake_case y se mapean al camelCase de
  la API con alias. Se valida con ``by_alias`` (el JSON real usa camelCase).
- ``extra="allow"``: si Google agrega campos nuevos, la ingesta no se rompe y
  además los conserva al guardar la copia en ``data/`` (RF-03: retener todo lo
  descargado). Es lo contrario del dominio (``extra="forbid"``) a propósito:
  allí un campo de más lo inventó nuestro agente y es un error; aquí lo agregó
  Google y es información legítima. Solo tipamos los campos que el sistema usa.
- Los tiempos son ``datetime`` con zona (RFC 3339, como los entrega la API).
  La conversión a ``hh:mm:ss`` relativos al inicio de la reunión ocurre en el
  preprocesamiento (fase 2), no aquí.
- Solo se modelan los recursos que necesita RF-01/RF-02. Los ``transcripts``
  (metadatos del documento de Docs) no se modelan porque el sistema lee las
  entradas directamente.

Referencia: https://developers.google.com/workspace/meet/api/reference/rest/v2
"""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class MeetModel(BaseModel):
    """Base común: camelCase en el JSON, snake_case en Python."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        extra="allow",
        frozen=True,
    )


# --- conferenceRecords ---------------------------------------------------------


class ConferenceRecord(MeetModel):
    """Respuesta de ``conferenceRecords.get``. ``name`` = ``conferenceRecords/{id}``."""

    name: str
    start_time: AwareDatetime
    end_time: AwareDatetime | None = None  # vacío mientras la reunión sigue activa
    expire_time: AwareDatetime | None = None
    space: str


# --- participants ----------------------------------------------------------------


class NamedUser(MeetModel):
    display_name: str


class SignedinUser(NamedUser):
    user: str  # "users/{id}"


class Participant(MeetModel):
    """Un participante. Exactamente uno de los tres tipos de usuario viene lleno."""

    name: str  # "conferenceRecords/{id}/participants/{id}"
    earliest_start_time: AwareDatetime | None = None
    latest_end_time: AwareDatetime | None = None
    signedin_user: SignedinUser | None = None
    anonymous_user: NamedUser | None = None
    phone_user: NamedUser | None = None

    @property
    def visible_name(self) -> str:
        """Nombre para mostrar, sea cual sea el tipo de usuario."""
        for user in (self.signedin_user, self.anonymous_user, self.phone_user):
            if user is not None:
                return user.display_name
        return "Desconocido"


class ListParticipantsResponse(MeetModel):
    participants: list[Participant] = []
    next_page_token: str | None = None
    total_size: int | None = None


# --- recordings ------------------------------------------------------------------

FileState = Literal["STATE_UNSPECIFIED", "STARTED", "ENDED", "FILE_GENERATED"]


class DriveDestination(MeetModel):
    file: str  # ID del archivo en Drive
    export_uri: str


class Recording(MeetModel):
    name: str  # "conferenceRecords/{id}/recordings/{id}"
    state: FileState
    start_time: AwareDatetime
    end_time: AwareDatetime | None = None
    drive_destination: DriveDestination | None = None


class ListRecordingsResponse(MeetModel):
    recordings: list[Recording] = []
    next_page_token: str | None = None


# --- transcripts.entries -----------------------------------------------------------


class TranscriptEntry(MeetModel):
    """Una intervención. ``participant`` es un nombre de recurso, no un nombre visible:
    para saber quién habló hay que cruzarlo con ``participants.list``."""

    name: str  # "conferenceRecords/{id}/transcripts/{id}/entries/{id}"
    participant: str
    text: str
    language_code: str
    start_time: AwareDatetime
    end_time: AwareDatetime


class ListTranscriptEntriesResponse(MeetModel):
    transcript_entries: list[TranscriptEntry] = []
    next_page_token: str | None = None


__all__ = [
    "ConferenceRecord",
    "DriveDestination",
    "ListParticipantsResponse",
    "ListRecordingsResponse",
    "ListTranscriptEntriesResponse",
    "Participant",
    "Recording",
    "TranscriptEntry",
]
