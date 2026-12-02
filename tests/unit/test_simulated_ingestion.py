"""RF-01: FuenteSimulada lee y valida los fixtures."""

import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from qa_stories.config import Configuracion
from qa_stories.ingestion import ModeUnavailable, create_source
from qa_stories.ingestion.base import InvalidMeetingId, MeetingNotFound, short_id
from qa_stories.ingestion.simulated import SimulatedSource


@pytest.fixture
def fuente(dir_sim_2611: Path) -> SimulatedSource:
    return SimulatedSource(dir_sim_2611.parent)


def test_obtiene_la_reunion_completa(fuente: SimulatedSource) -> None:
    meeting = fuente.fetch("sim-2611")
    assert meeting.record.name == "conferenceRecords/sim-2611"
    assert len(meeting.participants.participants) == 3
    assert len(meeting.recordings.recordings) == 1
    assert len(meeting.transcript_entries.transcript_entries) == 30
    assert meeting.frames is not None and len(meeting.frames) == 10


def test_acepta_el_nombre_de_recurso_completo(fuente: SimulatedSource) -> None:
    assert fuente.fetch("conferenceRecords/sim-2611").record.name.endswith("sim-2611")


def test_reunion_inexistente(fuente: SimulatedSource) -> None:
    with pytest.raises(MeetingNotFound, match="sim-9999"):
        fuente.fetch("sim-9999")


def test_sin_video_en_fixtures(fuente: SimulatedSource) -> None:
    meeting = fuente.fetch("sim-2611")
    assert fuente.video_fingerprint("sim-2611", meeting.recordings.recordings[0]) is None


def test_fixture_mal_formado_falla_al_validar(tmp_path: Path, dir_sim_2611: Path) -> None:
    copia = tmp_path / "sim-2611"
    shutil.copytree(dir_sim_2611, copia)
    (copia / "recordings.json").write_text('{"recordings": [{"name": "x"}]}', encoding="utf-8")
    with pytest.raises(ValidationError):
        SimulatedSource(tmp_path).fetch("sim-2611")


def test_frames_es_opcional(tmp_path: Path, dir_sim_2611: Path) -> None:
    copia = tmp_path / "sim-2611"
    shutil.copytree(dir_sim_2611, copia)
    (copia / "frames.json").unlink()
    assert SimulatedSource(tmp_path).fetch("sim-2611").frames is None


# --- id_corto ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "esperado"),
    [
        ("sim-2611", "sim-2611"),
        ("conferenceRecords/abc_123", "abc_123"),
        ("conferenceRecords/abc-123/", "abc-123"),
    ],
)
def test_id_corto(entry: str, esperado: str) -> None:
    assert short_id(entry) == esperado


@pytest.mark.parametrize(
    "entry", ["", "..", "../datos", "otra/ruta/x", "con espacio", "a/b/..", "x;rm"]
)
def test_id_corto_rechaza_ids_inseguros(entry: str) -> None:
    with pytest.raises(InvalidMeetingId):
        short_id(entry)


# --- crear_fuente ---------------------------------------------------------------


def test_crear_fuente_simulada() -> None:
    assert isinstance(create_source("simulado", Configuracion()), SimulatedSource)


def test_modo_real_aun_no_disponible() -> None:
    with pytest.raises(ModeUnavailable, match="fase 6"):
        create_source("real", Configuracion())
