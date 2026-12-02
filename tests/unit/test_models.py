"""Contratos de la sección 6: qué aceptan y qué rechazan."""

from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from qa_stories.domain.models import (
    ScreenEvent,
    Segment,
    StoryRecord,
    StoryTestCase,
    StructurerOutput,
    Timeline,
    VoiceEvent,
)


def registro_valido(**updates: Any) -> dict[str, Any]:
    """Un RegistroDeHistoria mínimo y válido, para variar un campo por prueba."""
    base: dict[str, Any] = {
        "story_id": "HU-18",
        "title": "Recuperar contraseña",
        "segments": [{"start": "00:00:42", "end": "00:04:30"}],
        "summary": "El usuario recibe un enlace por correo.",
        "expected_behavior": ["El enlace vence a los 30 minutos"],
        "test_cases": [{"description": "Enlace usado dos veces", "minute": "00:02:40"}],
        "edge_cases": [],
        "open_questions": [],
        "key_screenshots": ["frames/sim-2611/0105.png"],
        "id_confidence": 0.95,
        "confidence_reason": "El ID se dice y se ve en pantalla.",
    }
    base.update(updates)
    return base


# --- Tiempo -------------------------------------------------------------------


@pytest.mark.parametrize("t", ["00:00:00", "00:15:20", "01:59:59", "99:00:00"])
def test_tiempo_acepta_hh_mm_ss(t: str) -> None:
    assert Segment(start=t, end=t).start == t


@pytest.mark.parametrize(
    "t", ["15:20", "0:15:20", "00:60:00", "00:00:60", "00:15:20.5", "", "aa:bb:cc"]
)
def test_tiempo_rechaza_formatos_invalidos(t: str) -> None:
    with pytest.raises(ValidationError):
        StoryTestCase(description="x", minute=t)


# --- Eventos y línea de tiempo --------------------------------------------------


def test_eventos_tienen_tipo_por_defecto() -> None:
    voz = VoiceEvent(t="00:00:15", speaker="Laura", text="Hola")
    pantalla = ScreenEvent(t="00:00:50", frame="frames/x.png", description="Jira")
    assert voz.type == "voice"
    assert pantalla.type == "screen"
    assert pantalla.visible_ids == []


def test_ids_visibles_no_se_comparte_entre_instancias() -> None:
    # Pydantic copia los valores por defecto mutables; lo verificamos porque
    # el contrato usa `= []`.
    a = ScreenEvent(t="00:00:50", frame="a.png", description="a")
    a.visible_ids.append("HU-1")
    b = ScreenEvent(t="00:00:51", frame="b.png", description="b")
    assert b.visible_ids == []


def test_linea_de_tiempo_elige_el_modelo_segun_tipo() -> None:
    timeline = Timeline.model_validate(
        {
            "meeting_id": "sim-2611",
            "meeting_date": "2026-11-26",
            "events": [
                {"t": "00:00:15", "type": "voice", "speaker": "Laura", "text": "Hola"},
                {"t": "00:00:50", "type": "screen", "frame": "f.png", "description": "Jira"},
            ],
        }
    )
    assert timeline.meeting_date == date(2026, 11, 26)
    assert isinstance(timeline.events[0], VoiceEvent)
    assert isinstance(timeline.events[1], ScreenEvent)


def test_linea_de_tiempo_rechaza_tipo_desconocido() -> None:
    with pytest.raises(ValidationError):
        Timeline.model_validate(
            {
                "meeting_id": "sim-2611",
                "meeting_date": "2026-11-26",
                "events": [{"t": "00:00:15", "type": "chat", "text": "Hola"}],
            }
        )


# --- RegistroDeHistoria ----------------------------------------------------------


def test_registro_valido() -> None:
    record = StoryRecord.model_validate(registro_valido())
    assert record.story_id == "HU-18"


@pytest.mark.parametrize("story_id", ["HU18", "hu-18", "HU-", "HU-18a", "US-18", " HU-18"])
def test_registro_rechaza_ids_mal_formados(story_id: str) -> None:
    with pytest.raises(ValidationError):
        StoryRecord.model_validate(registro_valido(story_id=story_id))


def test_registro_exige_al_menos_un_segmento() -> None:
    with pytest.raises(ValidationError):
        StoryRecord.model_validate(registro_valido(segments=[]))


def test_registro_acepta_segmentos_no_contiguos() -> None:
    # RF-07: HU-18 vuelve en 09:05 sin cambiar la pantalla.
    segments = [
        {"start": "00:00:42", "end": "00:04:30"},
        {"start": "00:09:05", "end": "00:10:20"},
    ]
    record = StoryRecord.model_validate(registro_valido(segments=segments))
    assert len(record.segments) == 2


@pytest.mark.parametrize("confianza", [-0.01, 1.01])
def test_registro_rechaza_confianza_fuera_de_rango(confianza: float) -> None:
    with pytest.raises(ValidationError):
        StoryRecord.model_validate(registro_valido(id_confidence=confianza))


@pytest.mark.parametrize("confianza", [0, 0.69, 1])
def test_registro_acepta_confianza_en_rango(confianza: float) -> None:
    assert StoryRecord.model_validate(registro_valido(id_confidence=confianza))


def test_registro_rechaza_campos_faltantes() -> None:
    data = registro_valido()
    del data["confidence_reason"]
    with pytest.raises(ValidationError):
        StoryRecord.model_validate(data)


# --- SalidaEstructurador -----------------------------------------------------------


def test_salida_estructurador_ida_y_vuelta_json() -> None:
    output = StructurerOutput.model_validate(
        {
            "stories": [registro_valido()],
            "unassigned": [
                {
                    "start": "00:15:20",
                    "end": "00:16:20",
                    "reason": "No se dijo a qué historia aplica.",
                }
            ],
        }
    )
    assert StructurerOutput.model_validate_json(output.model_dump_json()) == output


# --- Campos fuera del contrato -------------------------------------------------


def test_registro_rechaza_campos_que_no_estan_en_el_contrato() -> None:
    # Si el agente inventa un campo, se rechaza en lugar de ignorarse.
    with pytest.raises(ValidationError, match="prioridad"):
        StoryRecord.model_validate(registro_valido(prioridad="alta"))


def test_evento_rechaza_campos_que_no_estan_en_el_contrato() -> None:
    with pytest.raises(ValidationError):
        VoiceEvent.model_validate(
            {"t": "00:00:15", "speaker": "Laura", "text": "Hola", "emocion": "feliz"}
        )


def test_salida_rechaza_campos_extra_en_tramos_sin_asignar() -> None:
    with pytest.raises(ValidationError):
        StructurerOutput.model_validate(
            {
                "stories": [],
                "unassigned": [
                    {"start": "00:15:20", "end": "00:16:20", "reason": "x", "historia": "HU-21"}
                ],
            }
        )
