"""Qué se indexa para la búsqueda: armar_fragmentos es puro, sin base."""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from tests.unit.reference_output import reference_output

from qa_stories.domain.models import Timeline
from qa_stories.domain.validation import ValidationResult, validate_output
from qa_stories.ingestion.base import read_meeting_folder
from qa_stories.persistence.repositories import Chunk, build_chunks
from qa_stories.preprocessing.timeline import build_timeline


@pytest.fixture
def timeline(dir_sim_2611: Path) -> Timeline:
    meeting = read_meeting_folder(dir_sim_2611)
    assert meeting.frames is not None
    return build_timeline("sim-2611", meeting, meeting.frames, ZoneInfo("UTC"))


@pytest.fixture
def validation(timeline: Timeline) -> ValidationResult:
    return validate_output(json.dumps(reference_output()), timeline)


@pytest.fixture
def chunks(timeline: Timeline, validation: ValidationResult) -> list[Chunk]:
    return build_chunks(timeline, validation.valid, validation.unassigned)


def de_tipo(chunks: list[Chunk], fragment_type: str) -> list[Chunk]:
    return [f for f in chunks if f.type == fragment_type]


def test_un_fragmento_por_evento(chunks: list[Chunk]) -> None:
    assert len(de_tipo(chunks, "voice")) == 30
    assert len(de_tipo(chunks, "screen")) == 10


def test_voz_lleva_hablante_y_rango(chunks: list[Chunk]) -> None:
    primera = de_tipo(chunks, "voice")[0]
    assert primera.text.startswith("Laura: Buenas")
    assert (primera.start_minute, primera.end_minute) == ("00:00:15", "00:00:42")


@pytest.mark.parametrize(
    ("minute", "historia"),
    [
        ("00:00:15", None),  # saludo, antes de cualquier segmento
        ("00:02:40", "HU-18"),
        ("00:04:30", "HU-20"),  # el fin de un segmento es el inicio del siguiente
        ("00:09:05", "HU-18"),  # la vuelta a HU-18 sin cambiar pantalla
        ("00:13:05", "HU-21"),
        ("00:15:20", None),  # tramo sin asignar
        ("00:17:30", None),  # despedida
    ],
)
def test_voz_asignada_por_segmento(chunks: list[Chunk], minute: str, historia: str | None) -> None:
    voice = next(f for f in de_tipo(chunks, "voice") if f.start_minute == minute)
    assert voice.story_id == historia


def test_pantalla_de_hu21_en_tramo_sin_asignar_no_se_asigna(chunks: list[Chunk]) -> None:
    # A las 15:25 la pantalla sigue en HU-21, pero lo dicho manda.
    screen = next(f for f in de_tipo(chunks, "screen") if f.start_minute == "00:15:25")
    assert screen.story_id is None
    assert screen.end_minute is None  # última pantalla


def test_registro_partido_en_piezas(chunks: list[Chunk]) -> None:
    hu18 = [f for f in de_tipo(chunks, "record") if f.story_id == "HU-18"]
    textos = [f.text for f in hu18]
    # resumen + 4 comportamientos + 4 casos + 1 borde + 0 preguntas
    assert len(hu18) == 10
    assert all(t.startswith("HU-18 Recuperar contraseña.") for t in textos)
    test_case = next(f for f in hu18 if "cambiar la contraseña desde el perfil" in f.text)
    assert (test_case.start_minute, test_case.end_minute) == ("00:09:05", "00:09:05")
    summary = next(f for f in hu18 if "Resumen:" in f.text)
    assert (summary.start_minute, summary.end_minute) == ("00:00:42", "00:10:20")


def test_tramo_sin_asignar_es_fragmento_sin_historia(chunks: list[Chunk]) -> None:
    span = next(f for f in chunks if "sin asignar" in f.text)
    assert span.type == "record"
    assert span.story_id is None
    assert "pendiente de revisar" in span.text
    assert (span.start_minute, span.end_minute) == ("00:15:20", "00:16:20")


def test_segmentos_solapados_gana_el_mas_reciente(timeline: Timeline) -> None:
    output = reference_output()
    output["stories"][1]["segments"] = [{"start": "00:03:00", "end": "00:09:05"}]
    validation = validate_output(json.dumps(output), timeline)
    chunks = build_chunks(timeline, validation.valid, validation.unassigned)
    voice = next(f for f in chunks if f.type == "voice" and f.start_minute == "00:03:15")
    assert voice.story_id == "HU-20"
