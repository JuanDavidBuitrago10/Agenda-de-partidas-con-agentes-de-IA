"""RNF-04: logs en JSON con el ID de reunión en cada línea."""

import json
import logging
from pathlib import Path

import pytest

from qa_historias.logs import FormateadorJson, configurar_logs, contexto_reunion


def formatear(mensaje: str, **extra: object) -> dict[str, object]:
    registro = logging.makeLogRecord(
        {"name": "qa_historias.x", "levelname": "INFO", "msg": mensaje}
    )
    for clave, valor in extra.items():
        setattr(registro, clave, valor)
    linea: dict[str, object] = json.loads(FormateadorJson().format(registro))
    return linea


def test_linea_json_con_reunion_id() -> None:
    with contexto_reunion("sim-2611"):
        linea = formatear("ingesta iniciada")
    assert linea["reunion_id"] == "sim-2611"
    assert linea["mensaje"] == "ingesta iniciada"
    assert linea["nivel"] == "INFO"


def test_fuera_de_contexto_reunion_id_es_nulo() -> None:
    assert formatear("arranque")["reunion_id"] is None


def test_contextos_anidados_se_restauran() -> None:
    with contexto_reunion("a"):
        with contexto_reunion("b"):
            assert formatear("x")["reunion_id"] == "b"
        assert formatear("x")["reunion_id"] == "a"


def test_campos_extra_se_incluyen() -> None:
    linea = formatear("ingesta terminada", archivos_escritos=["frames.json"])
    assert linea["archivos_escritos"] == ["frames.json"]


def test_tildes_sin_escapar() -> None:
    assert "reunión" in FormateadorJson().format(
        logging.makeLogRecord({"msg": "reunión", "levelname": "INFO"})
    )


def test_ingesta_emite_lineas_json(
    capsys: pytest.CaptureFixture[str], dir_sim_2611: Path, tmp_path: Path
) -> None:
    from qa_historias import pipeline
    from qa_historias.ingesta.simulada import FuenteSimulada

    configurar_logs("INFO")
    pipeline.ingerir(FuenteSimulada(dir_sim_2611.parent), "sim-2611", tmp_path)

    salida = capsys.readouterr().err.splitlines()
    lineas = [json.loads(texto) for texto in salida if texto.strip()]
    assert lineas, "la ingesta debería registrar al menos una línea"
    assert all(linea["reunion_id"] == "sim-2611" for linea in lineas)
