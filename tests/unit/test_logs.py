"""RNF-04: logs en JSON con el ID de reunión en cada línea."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from qa_stories.logs import JsonFormatter, command_log_file, configure_logging, meeting_context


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


# --- Log file with rotation ----------------------------------------------------


@pytest.fixture
def restore_package_logger() -> Iterator[None]:
    """Puts back the ``qa_stories`` handlers so a file handler doesn't leak into other tests."""
    logger = logging.getLogger("qa_stories")
    previous = list(logger.handlers)
    yield
    for handler in logger.handlers:
        if handler not in previous:
            handler.close()
    logger.handlers = previous


def _read_lines(file: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


@pytest.mark.usefixtures("restore_package_logger")
def test_file_gets_json_lines_with_meeting_id(tmp_path: Path) -> None:
    file = tmp_path / "logs" / "qa-run.log"
    handler = configure_logging("INFO", file)
    assert handler is not None

    with meeting_context("sim-2611"):
        logging.getLogger("qa_stories.pipeline").info("ingesta iniciada")
    handler.flush()

    lines = _read_lines(file)
    assert lines == [lines[0]]
    assert lines[0]["meeting_id"] == "sim-2611"
    assert lines[0]["message"] == "ingesta iniciada"


@pytest.mark.usefixtures("restore_package_logger")
def test_without_file_only_stderr(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert configure_logging("INFO") is None
    logging.getLogger("qa_stories.x").info("arranque")

    assert json.loads(capsys.readouterr().err)["message"] == "arranque"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("restore_package_logger")
def test_file_handler_rotates_at_utc_midnight(tmp_path: Path) -> None:
    handler = configure_logging("INFO", tmp_path / "qa.log", days=3)
    assert handler is not None
    assert handler.utc is True
    assert handler.when == "MIDNIGHT"
    assert handler.backupCount == 3


@pytest.mark.usefixtures("restore_package_logger")
def test_rollover_keeps_at_most_days_backups(tmp_path: Path) -> None:
    # Rotated names carry the date, so several rollovers on the same day overwrite one
    # file: old dated backups are what actually exercise the retention.
    days = 3
    file = tmp_path / "qa.log"
    for day in range(1, days + 4):
        (tmp_path / f"qa.log.2026-11-{day:02d}").write_text("{}\n", encoding="utf-8")
    handler = configure_logging("INFO", file, days=days)
    assert handler is not None

    handler.doRollover()

    backups = sorted(p.name for p in tmp_path.glob("qa.log.*"))
    assert len(backups) == days
    assert "qa.log.2026-11-01" not in backups


@pytest.mark.usefixtures("restore_package_logger")
def test_configuring_twice_does_not_duplicate_lines(tmp_path: Path) -> None:
    file = tmp_path / "qa.log"
    configure_logging("INFO", file)
    handler = configure_logging("INFO", file)
    assert handler is not None

    logging.getLogger("qa_stories.x").info("una vez")
    handler.flush()

    assert len(_read_lines(file)) == 1


@pytest.mark.usefixtures("restore_package_logger")
def test_unwritable_file_falls_back_to_stderr(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("", encoding="utf-8")

    assert configure_logging("INFO", blocker / "qa.log") is None

    entry = json.loads(capsys.readouterr().err)
    assert entry["level"] == "WARNING"
    assert entry["log_file"] == str(blocker / "qa.log")


def test_command_log_file_carries_the_command() -> None:
    assert command_log_file(Path("data/logs/qa.log"), "serve") == Path("data/logs/qa-serve.log")


@pytest.mark.usefixtures("restore_package_logger")
def test_cli_writes_one_file_per_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dir_sim_2611: Path
) -> None:
    from typer.testing import CliRunner

    from qa_stories.cli import app

    monkeypatch.setenv("QA_ARCHIVO_LOG", str(tmp_path / "logs" / "qa.log"))
    monkeypatch.setenv("QA_DIR_FIXTURES", str(dir_sim_2611.parent))
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path / "data"))

    result = CliRunner().invoke(app, ["ingest", "--modo", "simulado", "--reunion", "sim-2611"])

    assert result.exit_code == 0, result.output
    logging.getLogger("qa_stories").handlers[-1].flush()
    lines = _read_lines(tmp_path / "logs" / "qa-ingest.log")
    assert lines
    assert all(entry["meeting_id"] == "sim-2611" for entry in lines)
