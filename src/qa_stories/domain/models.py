"""Contratos de datos del dominio (sección 6 de la especificación).

Estos modelos son la frontera entre capas: ningún módulo pasa diccionarios
sueltos. También son la frontera entre agentes y código: el agente
estructurador devuelve JSON y el código lo convierte en ``SalidaEstructurador``.
Si no valida, no entra al sistema.

Dos detalles de implementación respecto al texto de la sección 6, sin cambiar
la forma de los datos:

1. ``Tiempo`` se declara como ``Annotated[str, Field(pattern=...)]``. Es un
   ``str`` igual que en la especificación, pero Pydantic valida el formato
   ``hh:mm:ss`` en cada campo que lo usa.
2. ``LineaDeTiempo.eventos`` usa una unión discriminada por ``tipo``. El JSON
   es idéntico; la diferencia es que Pydantic elige el modelo según ``tipo`` y
   da errores claros en lugar de probar los dos modelos a ciegas.

Las reglas que necesitan contexto (un minuto citado existe en la línea de
tiempo, una captura existe, etc.) no van aquí sino en ``validacion.py``
(RF-08, fase 3). Aquí solo va lo que se puede validar mirando un objeto solo.
"""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

# "hh:mm:ss". Horas de dos dígitos; minutos y segundos entre 00 y 59.
TIME_PATTERN = r"^\d{2}:[0-5]\d:[0-5]\d$"
Time = Annotated[str, Field(pattern=TIME_PATTERN)]

STORY_ID_PATTERN = r"^HU-\d+$"


def seconds_to_time(segundos: int) -> str:
    """``545`` → ``"00:09:05"``."""
    if segundos < 0:
        raise ValueError(f"Un tiempo no puede ser negativo: {segundos}")
    horas, resto = divmod(segundos, 3600)
    if horas > 99:
        raise ValueError(f"Un tiempo no puede superar 99 horas: {segundos} s")
    minutos, seg = divmod(resto, 60)
    return f"{horas:02d}:{minutos:02d}:{seg:02d}"


def time_to_seconds(t: str) -> int:
    """``"00:09:05"`` → ``545``. Útil para ordenar y comparar tiempos."""
    horas, minutos, segundos = (int(parte) for parte in t.split(":"))
    return horas * 3600 + minutos * 60 + segundos


class Contract(BaseModel):
    """Base de todos los contratos del dominio.

    ``extra="forbid"``: un campo que no está en el contrato es un error, no se
    ignora. Si el agente inventa un campo (por ejemplo ``prioridad``), la
    validación lo rechaza en vez de descartarlo en silencio. Es la misma idea
    de RF-08: lo inválido se reporta, no se corrige callando.
    """

    model_config = ConfigDict(extra="forbid")


# --- Línea de tiempo (salida del preprocesamiento, entrada del agente) --------


class VoiceEvent(Contract):
    t: Time
    type: Literal["voice"] = "voice"
    speaker: str
    text: str


class ScreenEvent(Contract):
    t: Time
    type: Literal["screen"] = "screen"
    frame: str  # ruta relativa del PNG
    description: str
    visible_ids: list[str] = []


Event = Annotated[VoiceEvent | ScreenEvent, Field(discriminator="type")]


class Timeline(Contract):
    meeting_id: str
    meeting_date: date
    events: list[Event]


# --- Salida del agente estructurador -----------------------------------------


class Segment(Contract):
    start: Time
    end: Time


class StoryTestCase(Contract):
    description: str
    minute: Time


class StoryRecord(Contract):
    story_id: str = Field(pattern=STORY_ID_PATTERN)
    title: str
    # Una historia puede tener varios segmentos no contiguos (RF-07).
    segments: list[Segment] = Field(min_length=1)
    summary: str
    expected_behavior: list[str]
    test_cases: list[StoryTestCase]
    edge_cases: list[str]
    open_questions: list[str]
    key_screenshots: list[str]
    id_confidence: float = Field(ge=0, le=1)
    confidence_reason: str


class UnassignedSpan(Contract):
    start: Time
    end: Time
    reason: str


class StructurerOutput(Contract):
    stories: list[StoryRecord]
    unassigned: list[UnassignedSpan]
