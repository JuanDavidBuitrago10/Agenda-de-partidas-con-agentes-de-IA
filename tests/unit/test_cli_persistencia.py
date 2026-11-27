"""Comandos de la fase 4 cuando falta configuración (sin tocar la base)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from qa_historias.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def rutas(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dir_sim_2611: Path) -> None:
    monkeypatch.setenv("QA_DIR_FIXTURES", str(dir_sim_2611.parent))
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path / "datos"))
    monkeypatch.setenv("QA_MODELO_ESTRUCTURADOR", "m")
    monkeypatch.setenv("QA_MODELO_EMBEDDINGS", "e")


@pytest.mark.parametrize(
    "args",
    [["migrar"], ["guardar", "--reunion", "sim-2611"]],
)
def test_sin_base_configurada(args: list[str]) -> None:
    resultado = runner.invoke(app, args)
    assert resultado.exit_code == 2
    assert "QA_DATABASE_URL" in resultado.stderr


def test_run_sin_llave(monkeypatch: pytest.MonkeyPatch) -> None:
    resultado = runner.invoke(app, ["run", "--modo", "simulado", "--reunion", "sim-2611"])
    assert resultado.exit_code == 2
    assert "QA_OPENROUTER_API_KEY" in resultado.stderr


def test_run_modo_real_no_disponible() -> None:
    resultado = runner.invoke(app, ["run", "--modo", "real", "--reunion", "sim-2611"])
    assert resultado.exit_code == 2
    assert "fase 6" in resultado.stderr


def test_preprocesar_sin_base_avisa(monkeypatch: pytest.MonkeyPatch) -> None:
    runner.invoke(app, ["ingest", "--modo", "simulado", "--reunion", "sim-2611"])
    resultado = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 0
    assert "no se guardaron en la base" in resultado.stdout
