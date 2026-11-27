"""Criterio de la fase 0: los fixtures de sim-2611 validan contra los modelos.

También fija el contenido del apéndice A (cantidades, hablantes y trampas), para
que un cambio accidental en los fixtures rompa una prueba y no un agente.
"""

import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from qa_historias.dominio.modelos import EventoPantalla
from qa_historias.ingesta.modelos_meet import (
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

FramesJson = TypeAdapter(list[EventoPantalla])


def leer(directorio: Path, nombre: str) -> str:
    return (directorio / nombre).read_text(encoding="utf-8")


@pytest.mark.parametrize("nombre", ARCHIVOS)
def test_archivo_existe_y_es_json(dir_sim_2611: Path, nombre: str) -> None:
    json.loads(leer(dir_sim_2611, nombre))


# --- Validan contra los modelos de la API real (RF-01) ----------------------------


def test_conference_record(dir_sim_2611: Path) -> None:
    registro = ConferenceRecord.model_validate_json(leer(dir_sim_2611, "conference_record.json"))
    assert registro.name == "conferenceRecords/sim-2611"
    assert registro.end_time is not None
    # Apéndice A: 18:40 minutos.
    assert (registro.end_time - registro.start_time).total_seconds() == 18 * 60 + 40


def test_participantes(dir_sim_2611: Path) -> None:
    respuesta = ListParticipantsResponse.model_validate_json(
        leer(dir_sim_2611, "participants.json")
    )
    nombres = {p.nombre_visible for p in respuesta.participants}
    assert nombres == {"Laura", "Andrés", "Camila"}


def test_grabacion_lista_para_descargar(dir_sim_2611: Path) -> None:
    respuesta = ListRecordingsResponse.model_validate_json(leer(dir_sim_2611, "recordings.json"))
    assert len(respuesta.recordings) == 1
    grabacion = respuesta.recordings[0]
    assert grabacion.state == "FILE_GENERATED"
    assert grabacion.drive_destination is not None


def test_entradas_del_transcript(dir_sim_2611: Path) -> None:
    entradas = ListTranscriptEntriesResponse.model_validate_json(
        leer(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    assert len(entradas) == 30
    inicios = [e.start_time for e in entradas]
    assert inicios == sorted(inicios)
    assert all(e.start_time < e.end_time for e in entradas)


def test_cada_entrada_apunta_a_un_participante_existente(dir_sim_2611: Path) -> None:
    participantes = ListParticipantsResponse.model_validate_json(
        leer(dir_sim_2611, "participants.json")
    ).participants
    entradas = ListTranscriptEntriesResponse.model_validate_json(
        leer(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    nombres_recurso = {p.name for p in participantes}
    assert {e.participant for e in entradas} <= nombres_recurso


def test_entradas_dentro_de_la_reunion(dir_sim_2611: Path) -> None:
    registro = ConferenceRecord.model_validate_json(leer(dir_sim_2611, "conference_record.json"))
    entradas = ListTranscriptEntriesResponse.model_validate_json(
        leer(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    assert registro.end_time is not None
    assert all(registro.start_time <= e.start_time <= registro.end_time for e in entradas)


# --- frames.json valida contra el contrato del dominio (RF-05) ----------------------


def test_frames(dir_sim_2611: Path) -> None:
    frames = FramesJson.validate_json(leer(dir_sim_2611, "frames.json"))
    assert len(frames) == 10
    assert [f.t for f in frames] == sorted(f.t for f in frames)
    for f in frames:
        # Ruta frames/sim-2611/MMSS.png según el apéndice A.2.
        assert f.frame == f"frames/sim-2611/{f.t[3:5]}{f.t[6:8]}.png"


def test_total_de_eventos_para_la_fase_2(dir_sim_2611: Path) -> None:
    # Fase 2: "La línea de tiempo de sim-2611 tiene 40 eventos".
    entradas = ListTranscriptEntriesResponse.model_validate_json(
        leer(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    frames = FramesJson.validate_json(leer(dir_sim_2611, "frames.json"))
    assert len(entradas) + len(frames) == 40


# --- Las dos trampas del apéndice A están presentes ---------------------------------


def test_trampa_vuelta_a_hu18_sin_cambiar_pantalla(dir_sim_2611: Path) -> None:
    entradas = ListTranscriptEntriesResponse.model_validate_json(
        leer(dir_sim_2611, "transcript_entries.json")
    ).transcript_entries
    frames = FramesJson.validate_json(leer(dir_sim_2611, "frames.json"))
    vuelta = next(e for e in entradas if "volviendo a lo de recuperar contraseña" in e.text)
    assert vuelta.start_time.strftime("%M:%S") == "09:05"
    # La pantalla visible en 09:05 es la última anterior (06:30), que no es de HU-18.
    ultima_pantalla = [f for f in frames if f.t <= "00:09:05"][-1]
    assert "HU-18" not in ultima_pantalla.ids_visibles


def test_trampa_tramo_sin_historia_con_hu21_en_pantalla(dir_sim_2611: Path) -> None:
    frames = FramesJson.validate_json(leer(dir_sim_2611, "frames.json"))
    frame_1525 = next(f for f in frames if f.t == "00:15:25")
    assert frame_1525.ids_visibles == ["HU-21"]
