"""Cada grabación es una reunión: reparto de una llamada con varias grabaciones."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from qa_historias import pipeline
from qa_historias.ingesta.base import (
    ARCHIVO_FRAMES,
    ARCHIVO_GRABACIONES,
    ARCHIVO_TRANSCRIPT,
    ARCHIVO_VIDEO,
    dividir_por_grabacion,
    id_de_grabacion,
    leer_carpeta_reunion,
)
from qa_historias.ingesta.modelos_meet import ListTranscriptEntriesResponse
from qa_historias.ingesta.simulada import FuenteSimulada


def grabacion(nombre: str, inicio: str, fin: str | None, estado: str = "FILE_GENERATED") -> Any:
    datos: dict[str, Any] = {
        "name": f"conferenceRecords/sim-2611/recordings/{nombre}",
        "state": estado,
        "startTime": f"2026-11-26T15:{inicio}.000Z",
    }
    if fin is not None:
        datos["endTime"] = f"2026-11-26T15:{fin}.000Z"
    return datos


@pytest.fixture
def fixtures(tmp_path: Path, dir_sim_2611: Path) -> Path:
    destino = tmp_path / "fixtures"
    shutil.copytree(dir_sim_2611, destino / "sim-2611")
    return destino


def con_grabaciones(fixtures: Path, *grabaciones: Any) -> Path:
    ruta = fixtures / "sim-2611" / ARCHIVO_GRABACIONES
    ruta.write_text(json.dumps({"recordings": list(grabaciones)}), encoding="utf-8")
    return fixtures


def test_ids_de_grabacion_estables() -> None:
    assert id_de_grabacion("sim-2611", 1) == "sim-2611"
    assert id_de_grabacion("sim-2611", 2) == "sim-2611-rec-2"


def test_una_grabacion_conserva_todo(dir_sim_2611: Path) -> None:
    division = dividir_por_grabacion("sim-2611", leer_carpeta_reunion(dir_sim_2611))
    assert [r.reunion_id for r in division.reuniones] == ["sim-2611"]
    unica = division.reuniones[0].datos
    assert len(unica.entradas_transcript.transcript_entries) == 30
    assert unica.frames is not None and len(unica.frames) == 10
    assert division.entradas_fuera_de_grabacion == 0


def test_dos_grabaciones_reparten_el_transcript(fixtures: Path) -> None:
    # Se detuvo la grabación en 10:00 y se reanudó en 10:10 (desordenadas a propósito).
    con_grabaciones(
        fixtures,
        grabacion("rec-b", "10:10", "18:40"),
        grabacion("rec-a", "00:00", "10:00"),
    )
    division = dividir_por_grabacion("sim-2611", leer_carpeta_reunion(fixtures / "sim-2611"))

    primera, segunda = division.reuniones
    assert (primera.reunion_id, segunda.reunion_id) == ("sim-2611", "sim-2611-rec-2")
    assert primera.grabacion.name.endswith("rec-a")
    entradas_1 = primera.datos.entradas_transcript.transcript_entries
    entradas_2 = segunda.datos.entradas_transcript.transcript_entries
    assert entradas_1[-1].text.startswith("Perfecto, lo agrego")  # 09:40
    assert entradas_2[0].text.startswith("Ahora la HU-21")  # 10:20
    assert len(entradas_1) + len(entradas_2) == 30
    # frames.json describe el video de la primera grabación.
    assert primera.datos.frames is not None
    assert segunda.datos.frames is None


def test_entradas_en_la_pausa_se_informan(fixtures: Path) -> None:
    # Pausa entre 09:00 y 10:00: quedan fuera 09:05 y 09:40.
    con_grabaciones(
        fixtures,
        grabacion("rec-a", "00:00", "09:00"),
        grabacion("rec-b", "10:00", "18:40"),
    )
    division = dividir_por_grabacion("sim-2611", leer_carpeta_reunion(fixtures / "sim-2611"))
    assert division.entradas_fuera_de_grabacion == 2


def test_grabacion_no_lista_se_omite_sin_cambiar_la_numeracion(fixtures: Path) -> None:
    con_grabaciones(
        fixtures,
        grabacion("rec-a", "00:00", "10:00", estado="STARTED"),
        grabacion("rec-b", "10:10", "18:40"),
    )
    division = dividir_por_grabacion("sim-2611", leer_carpeta_reunion(fixtures / "sim-2611"))
    assert [r.reunion_id for r in division.reuniones] == ["sim-2611-rec-2"]
    assert [o.reunion_id for o in division.omitidas] == ["sim-2611"]
    assert "STARTED" in division.omitidas[0].motivo


def test_ingesta_crea_una_carpeta_por_grabacion(fixtures: Path, tmp_path: Path) -> None:
    con_grabaciones(
        fixtures,
        grabacion("rec-a", "00:00", "10:00"),
        grabacion("rec-b", "10:10", "18:40"),
    )
    (fixtures / "sim-2611" / ARCHIVO_VIDEO).write_bytes(b"video de la primera")
    dir_datos = tmp_path / "datos"

    resultado = pipeline.ingerir(FuenteSimulada(fixtures), "sim-2611", dir_datos)

    assert [r.reunion_id for r in resultado.reuniones] == ["sim-2611", "sim-2611-rec-2"]
    primera = dir_datos / "reuniones" / "sim-2611"
    segunda = dir_datos / "reuniones" / "sim-2611-rec-2"
    assert (primera / ARCHIVO_VIDEO).is_file()
    assert (primera / ARCHIVO_FRAMES).is_file()
    assert not (segunda / ARCHIVO_VIDEO).exists()
    assert not (segunda / ARCHIVO_FRAMES).exists()
    # Cada carpeta tiene solo su grabación y sus entradas, en formato de la API.
    grabaciones_2 = json.loads((segunda / ARCHIVO_GRABACIONES).read_text(encoding="utf-8"))
    assert [g["name"] for g in grabaciones_2["recordings"]] == [
        "conferenceRecords/sim-2611/recordings/rec-b"
    ]
    entradas_2 = ListTranscriptEntriesResponse.model_validate_json(
        (segunda / ARCHIVO_TRANSCRIPT).read_text(encoding="utf-8")
    )
    assert entradas_2.transcript_entries[0].text.startswith("Ahora la HU-21")

    assert pipeline.ingerir(FuenteSimulada(fixtures), "sim-2611", dir_datos).sin_cambios


def test_llamada_sin_grabaciones_listas(fixtures: Path, tmp_path: Path) -> None:
    con_grabaciones(fixtures, grabacion("rec-a", "00:00", None, estado="STARTED"))
    resultado = pipeline.ingerir(FuenteSimulada(fixtures), "sim-2611", tmp_path / "datos")
    assert resultado.reuniones == []
    assert len(resultado.omitidas) == 1


def test_grabaciones_solapadas_no_cuentan_doble(fixtures: Path) -> None:
    con_grabaciones(
        fixtures,
        grabacion("rec-a", "00:00", "18:40"),
        grabacion("rec-b", "00:00", "18:40"),
    )
    division = dividir_por_grabacion("sim-2611", leer_carpeta_reunion(fixtures / "sim-2611"))
    assert division.entradas_fuera_de_grabacion == 0
