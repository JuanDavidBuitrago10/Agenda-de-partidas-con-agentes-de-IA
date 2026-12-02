"""Cada grabación es una reunión: reparto de una llamada con varias grabaciones."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from qa_stories import pipeline
from qa_stories.ingestion.base import (
    FRAMES_FILE,
    RECORDINGS_FILE,
    TRANSCRIPT_FILE,
    VIDEO_FILE,
    read_meeting_folder,
    recording_id,
    split_by_recording,
)
from qa_stories.ingestion.meet_models import ListTranscriptEntriesResponse
from qa_stories.ingestion.simulated import SimulatedSource


def recording(name: str, start: str, end: str | None, estado: str = "FILE_GENERATED") -> Any:
    data: dict[str, Any] = {
        "name": f"conferenceRecords/sim-2611/recordings/{name}",
        "state": estado,
        "startTime": f"2026-11-26T15:{start}.000Z",
    }
    if end is not None:
        data["endTime"] = f"2026-11-26T15:{end}.000Z"
    return data


@pytest.fixture
def fixtures(tmp_path: Path, dir_sim_2611: Path) -> Path:
    destination = tmp_path / "fixtures"
    shutil.copytree(dir_sim_2611, destination / "sim-2611")
    return destination


def con_grabaciones(fixtures: Path, *recordings: Any) -> Path:
    path = fixtures / "sim-2611" / RECORDINGS_FILE
    path.write_text(json.dumps({"recordings": list(recordings)}), encoding="utf-8")
    return fixtures


def test_ids_de_grabacion_estables() -> None:
    assert recording_id("sim-2611", 1) == "sim-2611"
    assert recording_id("sim-2611", 2) == "sim-2611-rec-2"


def test_una_grabacion_conserva_todo(dir_sim_2611: Path) -> None:
    division = split_by_recording("sim-2611", read_meeting_folder(dir_sim_2611))
    assert [r.meeting_id for r in division.meetings] == ["sim-2611"]
    unica = division.meetings[0].data
    assert len(unica.transcript_entries.transcript_entries) == 30
    assert unica.frames is not None and len(unica.frames) == 10
    assert division.entries_outside_recordings == 0


def test_dos_grabaciones_reparten_el_transcript(fixtures: Path) -> None:
    # Se detuvo la grabación en 10:00 y se reanudó en 10:10 (desordenadas a propósito).
    con_grabaciones(
        fixtures,
        recording("rec-b", "10:10", "18:40"),
        recording("rec-a", "00:00", "10:00"),
    )
    division = split_by_recording("sim-2611", read_meeting_folder(fixtures / "sim-2611"))

    primera, segunda = division.meetings
    assert (primera.meeting_id, segunda.meeting_id) == ("sim-2611", "sim-2611-rec-2")
    assert primera.recording.name.endswith("rec-a")
    entradas_1 = primera.data.transcript_entries.transcript_entries
    entradas_2 = segunda.data.transcript_entries.transcript_entries
    assert entradas_1[-1].text.startswith("Perfecto, lo agrego")  # 09:40
    assert entradas_2[0].text.startswith("Ahora la HU-21")  # 10:20
    assert len(entradas_1) + len(entradas_2) == 30
    # frames.json describe el video de la primera grabación.
    assert primera.data.frames is not None
    assert segunda.data.frames is None


def test_entradas_en_la_pausa_se_informan(fixtures: Path) -> None:
    # Pausa entre 09:00 y 10:00: quedan fuera 09:05 y 09:40.
    con_grabaciones(
        fixtures,
        recording("rec-a", "00:00", "09:00"),
        recording("rec-b", "10:00", "18:40"),
    )
    division = split_by_recording("sim-2611", read_meeting_folder(fixtures / "sim-2611"))
    assert division.entries_outside_recordings == 2


def test_grabacion_no_lista_se_omite_sin_cambiar_la_numeracion(fixtures: Path) -> None:
    con_grabaciones(
        fixtures,
        recording("rec-a", "00:00", "10:00", estado="STARTED"),
        recording("rec-b", "10:10", "18:40"),
    )
    division = split_by_recording("sim-2611", read_meeting_folder(fixtures / "sim-2611"))
    assert [r.meeting_id for r in division.meetings] == ["sim-2611-rec-2"]
    assert [o.meeting_id for o in division.skipped] == ["sim-2611"]
    assert "STARTED" in division.skipped[0].reason


def test_ingesta_crea_una_carpeta_por_grabacion(fixtures: Path, tmp_path: Path) -> None:
    con_grabaciones(
        fixtures,
        recording("rec-a", "00:00", "10:00"),
        recording("rec-b", "10:10", "18:40"),
    )
    (fixtures / "sim-2611" / VIDEO_FILE).write_bytes(b"video de la primera")
    dir_datos = tmp_path / "datos"

    result = pipeline.ingerir(SimulatedSource(fixtures), "sim-2611", dir_datos)

    assert [r.meeting_id for r in result.reuniones] == ["sim-2611", "sim-2611-rec-2"]
    primera = dir_datos / "meetings" / "sim-2611"
    segunda = dir_datos / "meetings" / "sim-2611-rec-2"
    assert (primera / VIDEO_FILE).is_file()
    assert (primera / FRAMES_FILE).is_file()
    assert not (segunda / VIDEO_FILE).exists()
    assert not (segunda / FRAMES_FILE).exists()
    # Cada carpeta tiene solo su grabación y sus entradas, en formato de la API.
    grabaciones_2 = json.loads((segunda / RECORDINGS_FILE).read_text(encoding="utf-8"))
    assert [g["name"] for g in grabaciones_2["recordings"]] == [
        "conferenceRecords/sim-2611/recordings/rec-b"
    ]
    entradas_2 = ListTranscriptEntriesResponse.model_validate_json(
        (segunda / TRANSCRIPT_FILE).read_text(encoding="utf-8")
    )
    assert entradas_2.transcript_entries[0].text.startswith("Ahora la HU-21")

    assert pipeline.ingerir(SimulatedSource(fixtures), "sim-2611", dir_datos).sin_cambios


def test_llamada_sin_grabaciones_listas(fixtures: Path, tmp_path: Path) -> None:
    con_grabaciones(fixtures, recording("rec-a", "00:00", None, estado="STARTED"))
    result = pipeline.ingerir(SimulatedSource(fixtures), "sim-2611", tmp_path / "datos")
    assert result.reuniones == []
    assert len(result.skipped) == 1


def test_grabaciones_solapadas_no_cuentan_doble(fixtures: Path) -> None:
    con_grabaciones(
        fixtures,
        recording("rec-a", "00:00", "18:40"),
        recording("rec-b", "00:00", "18:40"),
    )
    division = split_by_recording("sim-2611", read_meeting_folder(fixtures / "sim-2611"))
    assert division.entries_outside_recordings == 0
