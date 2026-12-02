"""Validación de la salida del estructurador (RF-08).

El agente propone; este módulo decide qué entra al sistema. Reglas:

1. Cada registro cumple el contrato ``RegistroDeHistoria`` (tipos, formato
   ``HU-<número>``, sin campos extra).
2. El ID aparece **dicho o visible** en la reunión: en ``ids_visibles`` de
   alguna pantalla, o en la voz como ``HU-20`` o como el número suelto ("la 20").
   Un número escrito en palabras ("la veinte") no basta por sí solo.
3. Cada ``minuto`` de ``casos_de_prueba`` es el ``t`` exacto de un evento.
4. Cada ruta de ``capturas_clave`` es el ``frame`` de un evento de pantalla.
5. Cada segmento (y cada tramo sin asignar) tiene ``inicio <= fin``.
6. Un ``story_id`` aparece una sola vez: varios tramos van como segmentos
   del mismo registro (RF-07). Un duplicado se rechaza.
7. ``confianza_id < 0.7`` no rechaza: marca el registro para revisión.

Un registro inválido **se rechaza y se reporta con sus motivos**; nunca se
corrige en silencio. Cada registro se valida por separado, así un error en una
historia no descarta las demás.

Este módulo es código puro del dominio: no lee archivos ni llama modelos.
"""

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from qa_stories.domain.models import (
    ScreenEvent,
    StoryRecord,
    Timeline,
    UnassignedSpan,
    VoiceEvent,
    time_to_seconds,
)

REVIEW_THRESHOLD = 0.7  # RF-08


class InvalidOutput(ValueError):
    """La salida no tiene la forma ``{"stories": [...], "unassigned": [...]}``."""


class ValidatedRecord(BaseModel):
    record: StoryRecord
    needs_review: bool  # True si confianza_id < UMBRAL_REVISION


class Rejection(BaseModel):
    """Un elemento de la salida que no entra al sistema, y por qué."""

    section: str  # "historias" | "sin_asignar"
    index: int
    story_id: str | None
    reasons: list[str]


class ValidationResult(BaseModel):
    valid: list[ValidatedRecord]
    unassigned: list[UnassignedSpan]
    rejected: list[Rejection]

    @property
    def in_review(self) -> list[str]:
        return [v.record.story_id for v in self.valid if v.needs_review]


# --- Reglas individuales ---------------------------------------------------------------


def id_mentioned(story_id: str, timeline: Timeline) -> bool:
    """Regla 2: ¿el ID se ve en pantalla o se dice en la reunión?"""
    numero = story_id.removeprefix("HU-")
    # "HU-20", "HU 20", "hu-20"... o el número suelto. El número no puede ser parte
    # de otro número: "50" no cuenta dentro de "50.000" ni de "150".
    patron = re.compile(
        rf"(?:\bHU[-\s]?{numero}\b)|(?<![\w.,]){numero}(?![\w]|[.,]\d)", re.IGNORECASE
    )
    for evento in timeline.events:
        if isinstance(evento, ScreenEvent) and story_id in evento.visible_ids:
            return True
        if isinstance(evento, VoiceEvent) and patron.search(evento.text):
            return True
    return False


def _rule_violations(record: StoryRecord, timeline: Timeline) -> list[str]:
    tiempos = {e.t for e in timeline.events}
    frames = {e.frame for e in timeline.events if isinstance(e, ScreenEvent)}
    reasons: list[str] = []

    if not id_mentioned(record.story_id, timeline):
        reasons.append(f"{record.story_id} no se dice ni se ve en la reunión")
    for caso in record.test_cases:
        if caso.minute not in tiempos:
            reasons.append(
                f"el caso de prueba {caso.description!r} cita el minuto {caso.minute}, "
                "que no es el de ningún evento"
            )
    for captura in record.key_screenshots:
        if captura not in frames:
            reasons.append(f"la captura {captura!r} no existe en la línea de tiempo")
    for segmento in record.segments:
        if time_to_seconds(segmento.start) > time_to_seconds(segmento.end):
            reasons.append(f"el segmento {segmento.start}–{segmento.end} termina antes de empezar")
    return reasons


def _pydantic_errors(error: ValidationError) -> list[str]:
    return [f"{'.'.join(str(p) for p in e['loc']) or 'record'}: {e['msg']}" for e in error.errors()]


# --- Validación completa ------------------------------------------------------------------


def _read_root(json_text: str) -> tuple[list[Any], list[Any]]:
    try:
        raiz = json.loads(json_text)
    except json.JSONDecodeError as error:
        raise InvalidOutput(f"La salida no es JSON: {error}") from error
    if not isinstance(raiz, dict):
        raise InvalidOutput("La salida debe ser un objeto JSON")
    claves = set(raiz)
    if claves != {"stories", "unassigned"}:
        raise InvalidOutput(
            f"La salida debe tener exactamente 'historias' y 'sin_asignar'; tiene {sorted(claves)}"
        )
    stories, unassigned = raiz["stories"], raiz["unassigned"]
    if not isinstance(stories, list) or not isinstance(unassigned, list):
        raise InvalidOutput("'stories' y 'unassigned' deben ser listas")
    return stories, unassigned


def validate_output(json_text: str, timeline: Timeline) -> ValidationResult:
    stories, tramos = _read_root(json_text)
    valid: list[ValidatedRecord] = []
    rejected: list[Rejection] = []
    vistos: set[str] = set()

    for index, elemento in enumerate(stories):
        story_id = elemento.get("story_id") if isinstance(elemento, dict) else None
        try:
            record = StoryRecord.model_validate(elemento)
        except ValidationError as error:
            rejected.append(
                Rejection(
                    section="stories",
                    index=index,
                    story_id=story_id if isinstance(story_id, str) else None,
                    reasons=_pydantic_errors(error),
                )
            )
            continue

        reasons = _rule_violations(record, timeline)
        if record.story_id in vistos:
            reasons.append(f"{record.story_id} está repetida; debe ser un solo registro")
        if reasons:
            rejected.append(
                Rejection(
                    section="stories",
                    index=index,
                    story_id=record.story_id,
                    reasons=reasons,
                )
            )
            continue

        vistos.add(record.story_id)
        valid.append(
            ValidatedRecord(record=record, needs_review=record.id_confidence < REVIEW_THRESHOLD)
        )

    unassigned: list[UnassignedSpan] = []
    for index, elemento in enumerate(tramos):
        try:
            tramo = UnassignedSpan.model_validate(elemento)
        except ValidationError as error:
            rejected.append(
                Rejection(
                    section="unassigned",
                    index=index,
                    story_id=None,
                    reasons=_pydantic_errors(error),
                )
            )
            continue
        if time_to_seconds(tramo.start) > time_to_seconds(tramo.end):
            rejected.append(
                Rejection(
                    section="unassigned",
                    index=index,
                    story_id=None,
                    reasons=[f"el tramo {tramo.start}–{tramo.end} termina antes de empezar"],
                )
            )
            continue
        unassigned.append(tramo)

    return ValidationResult(valid=valid, unassigned=unassigned, rejected=rejected)
