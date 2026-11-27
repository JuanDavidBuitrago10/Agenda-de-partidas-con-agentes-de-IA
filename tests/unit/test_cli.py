"""Criterio de RF-01 y de la fase 1, de punta a punta por la CLI.

``qa ingest --modo simulado --reunion sim-2611`` deja los archivos en
datos/reuniones/sim-2611/ y una segunda ejecución no cambia nada.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from qa_historias.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def rutas(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dir_sim_2611: Path) -> Path:
    dir_datos = tmp_path / "datos"
    monkeypatch.setenv("QA_DIR_FIXTURES", str(dir_sim_2611.parent))
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    return dir_datos


def test_ingest_simulado_y_luego_sin_cambios(rutas: Path) -> None:
    args = ["ingest", "--modo", "simulado", "--reunion", "sim-2611"]

    primera = runner.invoke(app, args)
    assert primera.exit_code == 0, primera.output
    assert "5 archivo(s)" in primera.stdout
    assert (rutas / "reuniones" / "sim-2611" / "transcript_entries.json").is_file()

    segunda = runner.invoke(app, args)
    assert segunda.exit_code == 0, segunda.output
    assert "sin cambios" in segunda.stdout


def test_reunion_inexistente_sale_con_error(rutas: Path) -> None:
    resultado = runner.invoke(app, ["ingest", "--modo", "simulado", "--reunion", "sim-9999"])
    assert resultado.exit_code == 1
    assert "sim-9999" in resultado.stderr


def test_id_inseguro_sale_con_error(rutas: Path) -> None:
    resultado = runner.invoke(app, ["ingest", "--modo", "simulado", "--reunion", "../x"])
    assert resultado.exit_code == 1


def test_modo_real_aun_no_disponible(rutas: Path) -> None:
    resultado = runner.invoke(app, ["ingest", "--modo", "real", "--reunion", "sim-2611"])
    assert resultado.exit_code == 2
    assert "fase 6" in resultado.stderr


def test_modo_por_defecto_sale_de_la_configuracion(
    rutas: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_MODO", "simulado")
    resultado = runner.invoke(app, ["ingest", "--reunion", "sim-2611"])
    assert resultado.exit_code == 0, resultado.output
