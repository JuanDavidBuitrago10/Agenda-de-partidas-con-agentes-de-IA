"""RNF-04: logs en JSON con el ID de reunión en cada línea."""

import json
import logging
from pathlib import Path

import pytest

from qa_stories.logs import JsonFormatter, configure_logging, meeting_context


def formatear(message: str, **extra: object) -> dict[str, object]:
    record = logging.makeLogRecord({"name": "qa_stories.x", "levelname": "INFO", "msg": message})
    for key, value in extra.items():
        setattr(record, key, value)
    entry: dict[str, object] = json.loads(JsonFormatter().format(record))
    return entry


def test_linea_json_con_reunion_id() -> None:
    with meeting_context("sim-2611"):
        entry = formatear("ingesta iniciada")
    assert entry["meeting_id"] == "sim-2611"
    assert entry["message"] == "ingesta iniciada"
    assert entry["level"] == "INFO"


def test_fuera_de_contexto_reunion_id_es_nulo() -> None:
    assert formatear("arranque")["meeting_id"] is None


def test_contextos_anidados_se_restauran() -> None:
    with meeting_context("a"):
        with meeting_context("b"):
            assert formatear("x")["meeting_id"] == "b"
        assert formatear("x")["meeting_id"] == "a"


def test_campos_extra_se_incluyen() -> None:
    entry = formatear("ingesta terminada", files_written=["frames.json"])
    assert entry["files_written"] == ["frames.json"]


def test_tildes_sin_escapar() -> None:
    assert "reunión" in JsonFormatter().format(
        logging.makeLogRecord({"msg": "reunión", "levelname": "INFO"})
    )


def test_ingesta_emite_lineas_json(
    capsys: pytest.CaptureFixture[str], dir_sim_2611: Path, tmp_path: Path
) -> None:
    from qa_stories import pipeline
    from qa_stories.ingestion.simulated import SimulatedSource

    configure_logging("INFO")
    pipeline.ingest(SimulatedSource(dir_sim_2611.parent), "sim-2611", tmp_path)

    output = capsys.readouterr().err.splitlines()
    lines = [json.loads(text) for text in output if text.strip()]
    assert lines, "la ingesta debería registrar al menos una línea"
    assert all(entry["meeting_id"] == "sim-2611" for entry in lines)
