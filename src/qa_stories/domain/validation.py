"""Validación de la salida del estructurador (RF-08).

El agente propone; este módulo decide qué entra al sistema. Reglas:

1. Cada registro cumple el contrato ``StoryRecord`` (tipos, ID ``HU-<número>``
   o número de Azure DevOps, sin campos extra).
2. Hay **evidencia del ID** en la reunión: se ve en pantalla (``visible_ids``),
   se dice (``HU-20``, "la 20", "172301", "172.301") o está en el título de la
   grabación. Un número escrito en palabras ("la veinte") no basta por sí solo.
   Sin evidencia, un ID del **catálogo** de historias conocidas se acepta pero
   **siempre queda para revisión** (el modelo lo relacionó por el tema); un ID
   que no está en ningún lado se rechaza: sería inventado.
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

    section: str  # "stories" | "unassigned"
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


def _number_pattern(number: str) -> str:
    """``172301`` also matches ``172.301`` / ``172,301`` / ``172 301`` (Spanish thousands)."""
    if len(number) <= 3:
        return number
    head = len(number) % 3 or 3
    groups = [number[:head]] + [number[i : i + 3] for i in range(head, len(number), 3)]
    return r"[.,\s]?".join(groups)


def id_evidence(story_id: str, timeline: Timeline) -> str | None:
    """Rule 2: where the ID shows up — "pantalla", "voz", "título" — or ``None``."""
    number = story_id.removeprefix("HU-")
    # "HU-20", "HU 20", "hu-20", "172301", "172.301"... The number cannot be part
    # of another number: "50" does not count inside "50.000" nor "150".
    pattern = re.compile(
        rf"(?:\bHU[-\s]?{number}\b)|(?<![\w.,]){_number_pattern(number)}(?![\w]|[.,]\d)",
        re.IGNORECASE,
    )
    for event in timeline.events:
        if isinstance(event, ScreenEvent) and story_id in event.visible_ids:
            return "pantalla"
    for event in timeline.events:
        if isinstance(event, VoiceEvent) and pattern.search(event.text):
            return "voz"
    if timeline.meeting_title and pattern.search(timeline.meeting_title):
        return "título"
    return None


def id_mentioned(story_id: str, timeline: Timeline) -> bool:
    return id_evidence(story_id, timeline) is not None


def _rule_violations(
    record: StoryRecord, timeline: Timeline, known_ids: frozenset[str]
) -> list[str]:
    tiempos = {e.t for e in timeline.events}
    frames = {e.frame for e in timeline.events if isinstance(e, ScreenEvent)}
    reasons: list[str] = []

    if not id_mentioned(record.story_id, timeline) and record.story_id not in known_ids:
        reasons.append(
            f"{record.story_id} no se dice, no se ve, no está en el título de la reunión "
            "ni en el catálogo de historias"
        )
    for test_case in record.test_cases:
        if test_case.minute not in tiempos:
            reasons.append(
                f"el caso de prueba {test_case.description!r} cita el minuto {test_case.minute}, "
                "que no es el de ningún evento"
            )
    for screenshot in record.key_screenshots:
        if screenshot not in frames:
            reasons.append(f"la captura {screenshot!r} no existe en la línea de tiempo")
    for segment in record.segments:
        if time_to_seconds(segment.start) > time_to_seconds(segment.end):
            reasons.append(f"el segmento {segment.start}–{segment.end} termina antes de empezar")
    return reasons


def _pydantic_errors(error: ValidationError) -> list[str]:
    return [f"{'.'.join(str(p) for p in e['loc']) or 'record'}: {e['msg']}" for e in error.errors()]


# --- Validación completa ------------------------------------------------------------------


def _read_root(json_text: str) -> tuple[list[Any], list[Any]]:
    try:
        root = json.loads(json_text)
    except json.JSONDecodeError as error:
        raise InvalidOutput(f"La salida no es JSON: {error}") from error
    if not isinstance(root, dict):
        raise InvalidOutput("La salida debe ser un objeto JSON")
    keys = set(root)
    if keys != {"stories", "unassigned"}:
        raise InvalidOutput(
            f"La salida debe tener exactamente 'historias' y 'sin_asignar'; tiene {sorted(keys)}"
        )
    stories, unassigned = root["stories"], root["unassigned"]
    if not isinstance(stories, list) or not isinstance(unassigned, list):
        raise InvalidOutput("'stories' y 'unassigned' deben ser listas")
    return stories, unassigned


def validate_output(
    json_text: str, timeline: Timeline, known_ids: frozenset[str] = frozenset()
) -> ValidationResult:
    """``known_ids``: the catalog of registered stories (rule 2, by topic)."""
    stories, spans = _read_root(json_text)
    valid: list[ValidatedRecord] = []
    rejected: list[Rejection] = []
    seen: set[str] = set()

    for index, item in enumerate(stories):
        story_id = item.get("story_id") if isinstance(item, dict) else None
        try:
            record = StoryRecord.model_validate(item)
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

        reasons = _rule_violations(record, timeline, known_ids)
        if record.story_id in seen:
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

        seen.add(record.story_id)
        # Matched only by topic (catalog, no evidence in the meeting): always reviewed.
        by_topic = not id_mentioned(record.story_id, timeline)
        valid.append(
            ValidatedRecord(
                record=record,
                needs_review=by_topic or record.id_confidence < REVIEW_THRESHOLD,
            )
        )

    unassigned: list[UnassignedSpan] = []
    for index, item in enumerate(spans):
        try:
            span = UnassignedSpan.model_validate(item)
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
        if time_to_seconds(span.start) > time_to_seconds(span.end):
            rejected.append(
                Rejection(
                    section="unassigned",
                    index=index,
                    story_id=None,
                    reasons=[f"el tramo {span.start}–{span.end} termina antes de empezar"],
                )
            )
            continue
        unassigned.append(span)

    return ValidationResult(valid=valid, unassigned=unassigned, rejected=rejected)
