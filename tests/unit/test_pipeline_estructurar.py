"""Paso 3 del pipeline y comando qa estructurar, con un cliente falso."""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from tests.unit.clientes_falsos import ClienteGuionado
from tests.unit.salida_referencia import salida_referencia
from typer.testing import CliRunner

from qa_historias import cli, pipeline
from qa_historias.config import Configuracion
from qa_historias.ingesta.base import ReunionNoEncontrada
from qa_historias.ingesta.simulada import FuenteSimulada

JSON_VALIDO = json.dumps(salida_referencia(), ensure_ascii=False)


@pytest.fixture
def dir_datos(tmp_path: Path, dir_sim_2611: Path) -> Path:
    datos = tmp_path / "datos"
    pipeline.ingerir(FuenteSimulada(dir_sim_2611.parent), "sim-2611", datos)
    pipeline.preprocesar("sim-2611", datos, ZoneInfo("UTC"))
    return datos


def archivos(carpeta: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in carpeta.iterdir()}


def test_estructura_y_valida(dir_datos: Path) -> None:
    resultado = pipeline.estructurar(
        "sim-2611", dir_datos, ClienteGuionado(JSON_VALIDO), "m", 0.0, 1000
    )
    validos = [v.registro.historia_id for v in resultado.validacion.validos]
    assert validos == ["HU-18", "HU-20", "HU-21"]
    assert resultado.intentos == 1


def test_solo_deja_estructura_json_en_disco(dir_datos: Path) -> None:
    # Decisión de la fase 4: el resultado validado queda en disco para que
    # `qa guardar` lo lea. Ningún otro archivo cambia (salvo estado.json).
    carpeta = dir_datos / "reuniones" / "sim-2611"
    antes = archivos(carpeta)
    resultado = pipeline.estructurar(
        "sim-2611", dir_datos, ClienteGuionado(JSON_VALIDO), "m", 0.0, 1000
    )
    despues = archivos(carpeta)

    cambiados = {n for n in despues if antes.get(n) != despues[n]}
    assert cambiados == {pipeline.ARCHIVO_ESTRUCTURA, pipeline.ARCHIVO_ESTADO}
    assert pipeline.leer_estructura(dir_datos, "sim-2611") == resultado
    assert "estructuracion" in pipeline.leer_estado(carpeta, "sim-2611").pasos


def test_rechazos_se_reportan_sin_tumbar_el_resto(dir_datos: Path) -> None:
    salida = salida_referencia()
    salida["historias"][2]["historia_id"] = "HU-99"
    resultado = pipeline.estructurar(
        "sim-2611", dir_datos, ClienteGuionado(json.dumps(salida)), "m", 0.0, 1000
    )
    assert len(resultado.validacion.validos) == 2
    assert resultado.validacion.rechazados[0].historia_id == "HU-99"


def test_sin_linea_de_tiempo(tmp_path: Path) -> None:
    with pytest.raises(ReunionNoEncontrada, match="qa preprocesar"):
        pipeline.estructurar("sim-2611", tmp_path, ClienteGuionado(), "m", 0.0, 1000)


# --- CLI ----------------------------------------------------------------------------------

runner = CliRunner()


@pytest.fixture
def entorno_cli(dir_datos: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    monkeypatch.setenv("QA_MODELO_ESTRUCTURADOR", "modelo-de-prueba")
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "llave-de-prueba")


def usar_cliente(monkeypatch: pytest.MonkeyPatch, *respuestas: str) -> None:
    def falso(config: Configuracion) -> ClienteGuionado:
        return ClienteGuionado(*respuestas)

    monkeypatch.setattr(cli, "crear_cliente", falso)


@pytest.mark.usefixtures("entorno_cli")
def test_cli_imprime_json_y_resumen(monkeypatch: pytest.MonkeyPatch) -> None:
    usar_cliente(monkeypatch, JSON_VALIDO)
    resultado = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 0, resultado.output
    impreso = json.loads(resultado.stdout)
    assert impreso["reunion_id"] == "sim-2611"
    assert len(impreso["validacion"]["validos"]) == 3
    assert "HU-18: Recuperar contraseña (00:00:42-00:04:30, 00:09:05-00:10:20)" in resultado.stderr
    assert "Sin asignar 00:15:20-00:16:20" in resultado.stderr


@pytest.mark.usefixtures("entorno_cli")
def test_cli_muestra_rechazos_y_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    salida = salida_referencia()
    salida["historias"][0]["confianza_id"] = 0.5
    salida["historias"][1]["capturas_clave"] = ["inventada.png"]
    usar_cliente(monkeypatch, json.dumps(salida))
    resultado = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 0
    assert "[revisión]" in resultado.stderr
    assert "RECHAZADO historias[1] HU-20" in resultado.stderr


@pytest.mark.usefixtures("entorno_cli")
def test_cli_respuesta_no_json(monkeypatch: pytest.MonkeyPatch) -> None:
    usar_cliente(monkeypatch, "nada", "nada")
    resultado = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 1
    assert "JSON válido" in resultado.stderr


@pytest.mark.usefixtures("entorno_cli")
def test_cli_sin_modelo_configurado(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MODELO_ESTRUCTURADOR", "")
    resultado = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 2
    assert "QA_MODELO_ESTRUCTURADOR" in resultado.stderr


@pytest.mark.usefixtures("entorno_cli")
def test_cli_sin_llave(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "")
    resultado = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 2
    assert "QA_OPENROUTER_API_KEY" in resultado.stderr
