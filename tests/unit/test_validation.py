"""RF-08: validación de la salida del estructurador."""

import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from tests.unit.reference_output import reference_output

from qa_stories.domain.models import Timeline, VoiceEvent
from qa_stories.domain.validation import (
    InvalidOutput,
    id_mentioned,
    validate_output,
)
from qa_stories.ingestion.base import read_meeting_folder
from qa_stories.preprocessing.timeline import build_timeline


@pytest.fixture
def timeline(dir_sim_2611: Path) -> Timeline:
    reunion = read_meeting_folder(dir_sim_2611)
    assert reunion.frames is not None
    return build_timeline("sim-2611", reunion, reunion.frames, ZoneInfo("UTC"))


def validar(output: dict[str, Any], timeline: Timeline) -> Any:
    return validate_output(json.dumps(output, ensure_ascii=False), timeline)


def con_historia(index: int, **updates: Any) -> dict[str, Any]:
    output = reference_output()
    output["stories"][index].update(updates)
    return output


# --- Caso feliz ------------------------------------------------------------------------


def test_salida_de_referencia_es_valida(timeline: Timeline) -> None:
    resultado = validar(reference_output(), timeline)
    assert resultado.rejected == []
    assert [v.record.story_id for v in resultado.valid] == ["HU-18", "HU-20", "HU-21"]
    assert len(resultado.unassigned) == 1
    assert resultado.in_review == []


# --- Regla 1: contrato ------------------------------------------------------------------


@pytest.mark.parametrize("story_id", ["HU18", "US-18", "hu-18"])
def test_rechaza_id_mal_formado(timeline: Timeline, story_id: str) -> None:
    resultado = validar(con_historia(0, story_id=story_id), timeline)
    assert [r.story_id for r in resultado.rejected] == [story_id]
    assert len(resultado.valid) == 2  # las otras historias siguen entrando


def test_rechaza_campos_fuera_del_contrato(timeline: Timeline) -> None:
    resultado = validar(con_historia(1, prioridad="alta"), timeline)
    assert resultado.rejected[0].story_id == "HU-20"
    assert any("prioridad" in m for m in resultado.rejected[0].reasons)


def test_rechaza_elemento_que_no_es_objeto(timeline: Timeline) -> None:
    output = reference_output()
    output["stories"].append("HU-22")
    resultado = validar(output, timeline)
    assert resultado.rejected[0].story_id is None


# --- Regla 2: ID dicho o visible ---------------------------------------------------------


def test_rechaza_id_que_no_aparece(timeline: Timeline) -> None:
    resultado = validar(con_historia(2, story_id="HU-99"), timeline)
    assert "HU-99 no se dice ni se ve" in resultado.rejected[0].reasons[0]


def test_id_visible_en_pantalla(timeline: Timeline) -> None:
    assert id_mentioned("HU-20", timeline)  # "la veinte" en palabras, pero visible


@pytest.mark.parametrize(
    ("text", "esperado"),
    [
        ("Empecemos por la HU-7", True),
        ("revisemos la hu 7 ahora", True),
        ("Hoy vemos la 7 y la 8", True),
        ("pruebo con 49.999, 50.000 y 50.001 filas", False),  # HU-50 no se menciona
        ("son 150 filas", False),
        ("la 7.", True),
    ],
)
def test_id_dicho_en_voz(text: str, esperado: bool) -> None:
    numero = "50" if "filas" in text else "7"
    timeline = Timeline(
        meeting_id="x",
        meeting_date="2026-11-26",  # type: ignore[arg-type]
        events=[VoiceEvent(t="00:00:01", speaker="Laura", text=text)],
    )
    assert id_mentioned(f"HU-{numero}", timeline) is esperado


# --- Reglas 3 y 4: minutos y capturas existen -------------------------------------------


def test_rechaza_minuto_que_no_es_de_ningun_evento(timeline: Timeline) -> None:
    output = reference_output()
    output["stories"][0]["test_cases"][0]["minute"] = "00:02:41"
    resultado = validar(output, timeline)
    assert "00:02:41" in resultado.rejected[0].reasons[0]


def test_rechaza_captura_inexistente(timeline: Timeline) -> None:
    resultado = validar(con_historia(0, key_screenshots=["frames/sim-2611/9999.png"]), timeline)
    assert "9999.png" in resultado.rejected[0].reasons[0]


def test_reporta_todos_los_motivos_juntos(timeline: Timeline) -> None:
    resultado = validar(
        con_historia(0, story_id="HU-99", key_screenshots=["no-existe.png"]), timeline
    )
    assert len(resultado.rejected[0].reasons) == 2


# --- Regla 5: tramos coherentes ------------------------------------------------------------


def test_rechaza_segmento_invertido(timeline: Timeline) -> None:
    resultado = validar(
        con_historia(1, segments=[{"start": "00:09:05", "end": "00:04:30"}]), timeline
    )
    assert "termina antes de empezar" in resultado.rejected[0].reasons[0]


def test_rechaza_tramo_sin_asignar_invertido(timeline: Timeline) -> None:
    output = reference_output()
    output["unassigned"][0].update(start="00:16:20", end="00:15:20")
    resultado = validar(output, timeline)
    assert resultado.unassigned == []
    assert resultado.rejected[0].section == "unassigned"


def test_rechaza_tramo_sin_asignar_mal_formado(timeline: Timeline) -> None:
    output = reference_output()
    output["unassigned"].append({"start": "15:20", "end": "00:16:20", "reason": "x"})
    resultado = validar(output, timeline)
    assert len(resultado.unassigned) == 1
    assert resultado.rejected[0].section == "unassigned"


# --- Regla 6: sin duplicados -------------------------------------------------------------


def test_rechaza_historia_duplicada(timeline: Timeline) -> None:
    output = reference_output()
    output["stories"].append(reference_output()["stories"][0])
    resultado = validar(output, timeline)
    assert len(resultado.valid) == 3
    assert "repetida" in resultado.rejected[0].reasons[0]


# --- Regla 7: revisión -------------------------------------------------------------------


@pytest.mark.parametrize(("confianza", "needs_review"), [(0.69, True), (0.7, False), (0.95, False)])
def test_confianza_baja_marca_para_revision(
    timeline: Timeline, confianza: float, needs_review: bool
) -> None:
    resultado = validar(con_historia(0, id_confidence=confianza), timeline)
    assert resultado.rejected == []
    assert resultado.valid[0].needs_review is needs_review
    assert (resultado.in_review == ["HU-18"]) is needs_review


# --- Forma general -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "no es json",
        "[]",
        '{"historias": []}',
        '{"historias": [], "sin_asignar": [], "extra": 1}',
        '{"historias": {}, "sin_asignar": []}',
    ],
)
def test_forma_general_invalida(timeline: Timeline, text: str) -> None:
    with pytest.raises(InvalidOutput):
        validate_output(text, timeline)
