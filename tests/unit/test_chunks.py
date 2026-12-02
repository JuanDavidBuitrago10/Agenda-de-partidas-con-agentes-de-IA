"""Qué se indexa para la búsqueda: armar_fragmentos es puro, sin base."""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from tests.unit.reference_output import reference_output

from qa_stories.domain.models import Timeline
from qa_stories.domain.validation import ValidationResult, validate_output
from qa_stories.ingestion.base import leer_carpeta_reunion
from qa_stories.persistence.repositories import Fragmento, armar_fragmentos
from qa_stories.preprocessing.timeline import construir_linea_de_tiempo


@pytest.fixture
def linea(dir_sim_2611: Path) -> Timeline:
    reunion = leer_carpeta_reunion(dir_sim_2611)
    assert reunion.frames is not None
    return construir_linea_de_tiempo("sim-2611", reunion, reunion.frames, ZoneInfo("UTC"))


@pytest.fixture
def validacion(linea: Timeline) -> ValidationResult:
    return validate_output(json.dumps(reference_output()), linea)


@pytest.fixture
def fragmentos(linea: Timeline, validacion: ValidationResult) -> list[Fragmento]:
    return armar_fragmentos(linea, validacion.valid, validacion.unassigned)


def de_tipo(fragmentos: list[Fragmento], fragment_type: str) -> list[Fragmento]:
    return [f for f in fragmentos if f.type == fragment_type]


def test_un_fragmento_por_evento(fragmentos: list[Fragmento]) -> None:
    assert len(de_tipo(fragmentos, "voice")) == 30
    assert len(de_tipo(fragmentos, "screen")) == 10


def test_voz_lleva_hablante_y_rango(fragmentos: list[Fragmento]) -> None:
    primera = de_tipo(fragmentos, "voice")[0]
    assert primera.text.startswith("Laura: Buenas")
    assert (primera.minuto_inicio, primera.minuto_fin) == ("00:00:15", "00:00:42")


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
def test_voz_asignada_por_segmento(
    fragmentos: list[Fragmento], minute: str, historia: str | None
) -> None:
    voz = next(f for f in de_tipo(fragmentos, "voice") if f.minuto_inicio == minute)
    assert voz.story_id == historia


def test_pantalla_de_hu21_en_tramo_sin_asignar_no_se_asigna(fragmentos: list[Fragmento]) -> None:
    # A las 15:25 la pantalla sigue en HU-21, pero lo dicho manda.
    pantalla = next(f for f in de_tipo(fragmentos, "screen") if f.minuto_inicio == "00:15:25")
    assert pantalla.story_id is None
    assert pantalla.minuto_fin is None  # última pantalla


def test_registro_partido_en_piezas(fragmentos: list[Fragmento]) -> None:
    hu18 = [f for f in de_tipo(fragmentos, "record") if f.story_id == "HU-18"]
    textos = [f.text for f in hu18]
    # resumen + 4 comportamientos + 4 casos + 1 borde + 0 preguntas
    assert len(hu18) == 10
    assert all(t.startswith("HU-18 Recuperar contraseña.") for t in textos)
    caso = next(f for f in hu18 if "cambiar la contraseña desde el perfil" in f.text)
    assert (caso.minuto_inicio, caso.minuto_fin) == ("00:09:05", "00:09:05")
    summary = next(f for f in hu18 if "Resumen:" in f.text)
    assert (summary.minuto_inicio, summary.minuto_fin) == ("00:00:42", "00:10:20")


def test_tramo_sin_asignar_es_fragmento_sin_historia(fragmentos: list[Fragmento]) -> None:
    tramo = next(f for f in fragmentos if "sin asignar" in f.text)
    assert tramo.type == "record"
    assert tramo.story_id is None
    assert "pendiente de revisar" in tramo.text
    assert (tramo.minuto_inicio, tramo.minuto_fin) == ("00:15:20", "00:16:20")


def test_segmentos_solapados_gana_el_mas_reciente(linea: Timeline) -> None:
    salida = reference_output()
    salida["stories"][1]["segments"] = [{"start": "00:03:00", "end": "00:09:05"}]
    validacion = validate_output(json.dumps(salida), linea)
    fragmentos = armar_fragmentos(linea, validacion.valid, validacion.unassigned)
    voz = next(f for f in fragmentos if f.type == "voice" and f.minuto_inicio == "00:03:15")
    assert voz.story_id == "HU-20"
