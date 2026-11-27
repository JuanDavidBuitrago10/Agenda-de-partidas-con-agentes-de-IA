"""RF-01: FuenteSimulada lee y valida los fixtures."""

import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from qa_historias.config import Configuracion
from qa_historias.ingesta import ModoNoDisponible, crear_fuente
from qa_historias.ingesta.base import IdDeReunionInvalido, ReunionNoEncontrada, id_corto
from qa_historias.ingesta.simulada import FuenteSimulada


@pytest.fixture
def fuente(dir_sim_2611: Path) -> FuenteSimulada:
    return FuenteSimulada(dir_sim_2611.parent)


def test_obtiene_la_reunion_completa(fuente: FuenteSimulada) -> None:
    reunion = fuente.obtener("sim-2611")
    assert reunion.registro.name == "conferenceRecords/sim-2611"
    assert len(reunion.participantes.participants) == 3
    assert len(reunion.grabaciones.recordings) == 1
    assert len(reunion.entradas_transcript.transcript_entries) == 30
    assert reunion.frames is not None and len(reunion.frames) == 10


def test_acepta_el_nombre_de_recurso_completo(fuente: FuenteSimulada) -> None:
    assert fuente.obtener("conferenceRecords/sim-2611").registro.name.endswith("sim-2611")


def test_reunion_inexistente(fuente: FuenteSimulada) -> None:
    with pytest.raises(ReunionNoEncontrada, match="sim-9999"):
        fuente.obtener("sim-9999")


def test_sin_video_en_fixtures(fuente: FuenteSimulada) -> None:
    reunion = fuente.obtener("sim-2611")
    assert fuente.huella_video("sim-2611", reunion.grabaciones.recordings[0]) is None


def test_fixture_mal_formado_falla_al_validar(tmp_path: Path, dir_sim_2611: Path) -> None:
    copia = tmp_path / "sim-2611"
    shutil.copytree(dir_sim_2611, copia)
    (copia / "recordings.json").write_text('{"recordings": [{"name": "x"}]}', encoding="utf-8")
    with pytest.raises(ValidationError):
        FuenteSimulada(tmp_path).obtener("sim-2611")


def test_frames_es_opcional(tmp_path: Path, dir_sim_2611: Path) -> None:
    copia = tmp_path / "sim-2611"
    shutil.copytree(dir_sim_2611, copia)
    (copia / "frames.json").unlink()
    assert FuenteSimulada(tmp_path).obtener("sim-2611").frames is None


# --- id_corto ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("sim-2611", "sim-2611"),
        ("conferenceRecords/abc_123", "abc_123"),
        ("conferenceRecords/abc-123/", "abc-123"),
    ],
)
def test_id_corto(entrada: str, esperado: str) -> None:
    assert id_corto(entrada) == esperado


@pytest.mark.parametrize(
    "entrada", ["", "..", "../datos", "otra/ruta/x", "con espacio", "a/b/..", "x;rm"]
)
def test_id_corto_rechaza_ids_inseguros(entrada: str) -> None:
    with pytest.raises(IdDeReunionInvalido):
        id_corto(entrada)


# --- crear_fuente ---------------------------------------------------------------


def test_crear_fuente_simulada() -> None:
    assert isinstance(crear_fuente("simulado", Configuracion()), FuenteSimulada)


def test_modo_real_aun_no_disponible() -> None:
    with pytest.raises(ModoNoDisponible, match="fase 6"):
        crear_fuente("real", Configuracion())
