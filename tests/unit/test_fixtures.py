"""Criterio de la fase 0: los fixtures de sim-2611 validan contra los modelos.

También fija el contenido del apéndice A (cantidades, hablantes y trampas), para
que un cambio accidental en los fixtures rompa una prueba y no un agente.
"""

import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from qa_stories.domain.models import ScreenEvent
from qa_stories.ingestion.meet_models import (
    ConferenceRecord,
    ListParticipantsResponse,
    ListRecordingsResponse,
    ListTranscriptEntriesResponse,
)

ARCHIVOS = [
    "conference_record.json",
    "participants.json",
    "recordings.json",
    "transcript_entries.json",
    "frames.json",
]

FramesJson = TypeAdapter(list[ScreenEvent])


def read(directorio: Path, name: str) -> str:
    return (directorio / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ARCHIVOS)
def test_archivo_existe_y_es_json(dir_sim_2611: Path, name: str) -> None:
    json.loads(read(dir_sim_2611, name))


# --- Validan contra los modelos de la API real (RF-01) ----------------------------


def test_conference_record(dir_sim_2611: Path) -> None:
    record = ConferenceRecord.model_validate_json(read(dir_sim_2611, "conference_record.json"))
    assert record.name == "conferenceRecords/sim-2611"
    assert record.end_time is not None
    # Apéndice A: 18:40 minutos.
    assert (record.end_time - record.start_time).total_seconds() == 18 * 60 + 40


def test_participantes(dir_sim_2611: Path) -> None:
    response = ListParticipantsResponse.model_validate_json(read(dir_sim_2611, "participants.json"))
    names = {p.visible_name for p in response.participants}
    assert names == {"Laura", "Andrés", "Camila"}


def test_grabacion_lista_para_descargar(dir_sim_2611: Path) -> None:
    response = ListRecordingsResponse.model_validate_json(read(dir_sim_2611, "recordings.json"))
    assert len(response.recordings) == 1
    recording = response.recordings[0]
    assert recording.state == "FILE_GENERATED"
    assert recording.drive_destination is not None


def test_entradas_del_transcript(dir_sim_2611: Path) -> None:
    entries = ListTranscriptEntriesResponse.model_validate_json(
        read(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    assert len(entries) == 30
    inicios = [e.start_time for e in entries]
    assert inicios == sorted(inicios)
    assert all(e.start_time < e.end_time for e in entries)


def test_cada_entrada_apunta_a_un_participante_existente(dir_sim_2611: Path) -> None:
    participants = ListParticipantsResponse.model_validate_json(
        read(dir_sim_2611, "participants.json")
    ).participants
    entries = ListTranscriptEntriesResponse.model_validate_json(
        read(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    nombres_recurso = {p.name for p in participants}
    assert {e.participant for e in entries} <= nombres_recurso


def test_entradas_dentro_de_la_reunion(dir_sim_2611: Path) -> None:
    record = ConferenceRecord.model_validate_json(read(dir_sim_2611, "conference_record.json"))
    entries = ListTranscriptEntriesResponse.model_validate_json(
        read(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    assert record.end_time is not None
    assert all(record.start_time <= e.start_time <= record.end_time for e in entries)


# --- frames.json valida contra el contrato del dominio (RF-05) ----------------------


def test_frames(dir_sim_2611: Path) -> None:
    frames = FramesJson.validate_json(read(dir_sim_2611, "frames.json"))
    assert len(frames) == 10
    assert [f.t for f in frames] == sorted(f.t for f in frames)
    for f in frames:
        # Ruta frames/sim-2611/MMSS.png según el apéndice A.2.
        assert f.frame == f"frames/sim-2611/{f.t[3:5]}{f.t[6:8]}.png"


def test_total_de_eventos_para_la_fase_2(dir_sim_2611: Path) -> None:
    # Fase 2: "La línea de tiempo de sim-2611 tiene 40 eventos".
    entries = ListTranscriptEntriesResponse.model_validate_json(
        read(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    frames = FramesJson.validate_json(read(dir_sim_2611, "frames.json"))
    assert len(entries) + len(frames) == 40


# --- Las dos trampas del apéndice A están presentes ---------------------------------


def test_trampa_vuelta_a_hu18_sin_cambiar_pantalla(dir_sim_2611: Path) -> None:
    entries = ListTranscriptEntriesResponse.model_validate_json(
        read(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    frames = FramesJson.validate_json(read(dir_sim_2611, "frames.json"))
    vuelta = next(e for e in entries if "volviendo a lo de recuperar contraseña" in e.text)
    assert vuelta.start_time.strftime("%M:%S") == "09:05"
    # La pantalla visible en 09:05 es la última anterior (06:30), que no es de HU-18.
    ultima_pantalla = [f for f in frames if f.t <= "00:09:05"][-1]
    assert "HU-18" not in ultima_pantalla.visible_ids


def test_trampa_tramo_sin_historia_con_hu21_en_pantalla(dir_sim_2611: Path) -> None:
    frames = FramesJson.validate_json(read(dir_sim_2611, "frames.json"))
    frame_1525 = next(f for f in frames if f.t == "00:15:25")
    assert frame_1525.visible_ids == ["HU-21"]
