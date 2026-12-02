"""RNF-04: logs en JSON con el ID de reunión en cada línea."""

import json
import logging
from pathlib import Path

import pytest

from qa_stories.logs import FormateadorJson, configurar_logs, contexto_reunion


def formatear(mensaje: str, **extra: object) -> dict[str, object]:
    record = logging.makeLogRecord({"name": "qa_stories.x", "levelname": "INFO", "msg": mensaje})
    for clave, valor in extra.items():
        setattr(record, clave, valor)
    timeline: dict[str, object] = json.loads(FormateadorJson().format(record))
    return timeline


def test_linea_json_con_reunion_id() -> None:
    with contexto_reunion("sim-2611"):
        timeline = formatear("ingesta iniciada")
    assert timeline["reunion_id"] == "sim-2611"
    assert timeline["mensaje"] == "ingesta iniciada"
    assert timeline["nivel"] == "INFO"


def test_fuera_de_contexto_reunion_id_es_nulo() -> None:
    assert formatear("arranque")["reunion_id"] is None


def test_contextos_anidados_se_restauran() -> None:
    with contexto_reunion("a"):
        with contexto_reunion("b"):
            assert formatear("x")["reunion_id"] == "b"
        assert formatear("x")["reunion_id"] == "a"


def test_campos_extra_se_incluyen() -> None:
    timeline = formatear("ingesta terminada", archivos_escritos=["frames.json"])
    assert timeline["archivos_escritos"] == ["frames.json"]


def test_tildes_sin_escapar() -> None:
    assert "reunión" in FormateadorJson().format(
        logging.makeLogRecord({"msg": "reunión", "levelname": "INFO"})
    )


def test_ingesta_emite_lineas_json(
    capsys: pytest.CaptureFixture[str], dir_sim_2611: Path, tmp_path: Path
) -> None:
    from qa_stories import pipeline
    from qa_stories.ingestion.simulated import SimulatedSource

    configurar_logs("INFO")
    pipeline.ingerir(SimulatedSource(dir_sim_2611.parent), "sim-2611", tmp_path)

    output = capsys.readouterr().err.splitlines()
    lines = [json.loads(text) for text in output if text.strip()]
    assert lines, "la ingesta debería registrar al menos una línea"
    assert all(timeline["reunion_id"] == "sim-2611" for timeline in lines)
