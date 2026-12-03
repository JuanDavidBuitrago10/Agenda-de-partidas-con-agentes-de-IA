"""Paso 3 del pipeline y comando qa estructurar, con un cliente falso."""

import json
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from tests.unit.fake_clients import ScriptedModel
from tests.unit.reference_output import reference_output
from typer.testing import CliRunner

from qa_stories import cli, pipeline
from qa_stories.config import Settings
from qa_stories.domain.models import Timeline, VoiceEvent
from qa_stories.ingestion.base import MeetingNotFound
from qa_stories.ingestion.simulated import SimulatedSource

JSON_VALIDO = json.dumps(reference_output(), ensure_ascii=False)


@pytest.fixture
def data_dir(tmp_path: Path, dir_sim_2611: Path) -> Path:
    data = tmp_path / "datos"
    pipeline.ingest(SimulatedSource(dir_sim_2611.parent), "sim-2611", data)
    pipeline.preprocess("sim-2611", data, ZoneInfo("UTC"))
    return data


def files(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_estructura_y_valida(data_dir: Path) -> None:
    result = pipeline.structure("sim-2611", data_dir, ScriptedModel(JSON_VALIDO), 2)
    valid = [v.record.story_id for v in result.validation.valid]
    assert valid == ["HU-18", "HU-20", "HU-21"]
    assert result.attempts == 1


def test_solo_deja_estructura_json_en_disco(data_dir: Path) -> None:
    # Decisión de la fase 4: el resultado validado queda en disco para que
    # `qa guardar` lo lea. Ningún otro archivo cambia (salvo state.json).
    folder = data_dir / "meetings" / "sim-2611"
    antes = files(folder)
    result = pipeline.structure("sim-2611", data_dir, ScriptedModel(JSON_VALIDO), 2)
    despues = files(folder)

    cambiados = {n for n in despues if antes.get(n) != despues[n]}
    assert cambiados == {pipeline.STRUCTURE_FILE, pipeline.STATE_FILE}
    assert pipeline.read_structure(data_dir, "sim-2611") == result
    assert "estructuracion" in pipeline.read_state(folder, "sim-2611").steps


def test_rechazos_se_reportan_sin_tumbar_el_resto(data_dir: Path) -> None:
    output = reference_output()
    output["stories"][2]["story_id"] = "HU-99"
    # The model repeats the invalid record on the retry: it is rejected, not fixed.
    model = ScriptedModel(json.dumps(output), json.dumps(output))
    result = pipeline.structure("sim-2611", data_dir, model, 2)
    assert result.attempts == 2
    assert len(result.validation.valid) == 2
    assert result.validation.rejected[0].story_id == "HU-99"


def test_sin_linea_de_tiempo(tmp_path: Path) -> None:
    with pytest.raises(MeetingNotFound, match="qa preprocesar"):
        pipeline.structure("sim-2611", tmp_path, ScriptedModel(), 2)


# --- CLI ----------------------------------------------------------------------------------

runner = CliRunner()


@pytest.fixture
def entorno_cli(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(data_dir))
    monkeypatch.setenv("QA_MODELO_ESTRUCTURADOR", "modelo-de-prueba")
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "llave-de-prueba")


def usar_cliente(monkeypatch: pytest.MonkeyPatch, *respuestas: str) -> None:
    def falso(config: Settings, agent: str) -> ScriptedModel:
        return ScriptedModel(*respuestas)

    monkeypatch.setattr(cli, "create_model", falso)


@pytest.mark.usefixtures("entorno_cli")
def test_cli_imprime_json_y_resumen(monkeypatch: pytest.MonkeyPatch) -> None:
    usar_cliente(monkeypatch, JSON_VALIDO)
    result = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert result.exit_code == 0, result.output
    impreso = json.loads(result.stdout)
    assert impreso["meeting_id"] == "sim-2611"
    assert len(impreso["validation"]["valid"]) == 3
    assert "HU-18: Recuperar contraseña (00:00:42-00:04:30, 00:09:05-00:10:20)" in result.stderr
    assert "Sin asignar 00:15:20-00:16:20" in result.stderr


@pytest.mark.usefixtures("entorno_cli")
def test_cli_muestra_rechazos_y_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    output = reference_output()
    output["stories"][0]["id_confidence"] = 0.5
    output["stories"][1]["key_screenshots"] = ["inventada.png"]
    usar_cliente(monkeypatch, json.dumps(output), json.dumps(output))
    result = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert result.exit_code == 0
    assert "[revisión]" in result.stderr
    assert "RECHAZADO stories[1] HU-20" in result.stderr


@pytest.mark.usefixtures("entorno_cli")
def test_cli_respuesta_no_json(monkeypatch: pytest.MonkeyPatch) -> None:
    usar_cliente(monkeypatch, "nada", "nada")
    result = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert result.exit_code == 1
    assert "JSON válido" in result.stderr


@pytest.mark.usefixtures("entorno_cli")
def test_cli_sin_modelo_configurado(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MODELO_ESTRUCTURADOR", "")
    result = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert result.exit_code == 2
    assert "QA_MODELO_ESTRUCTURADOR" in result.stderr


@pytest.mark.usefixtures("entorno_cli")
def test_cli_sin_llave(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "")
    result = runner.invoke(cli.app, ["estructurar", "--reunion", "sim-2611"])
    assert result.exit_code == 2
    assert "QA_OPENROUTER_API_KEY" in result.stderr


# --- Participants of the meeting row --------------------------------------------------------


def _timeline_with_speakers(*speakers: str) -> Timeline:
    return Timeline(
        meeting_id="vid-1",
        meeting_date=date(2026, 12, 2),
        events=[
            VoiceEvent(t=f"00:00:{i:02d}", speaker=s, text="hola") for i, s in enumerate(speakers)
        ],
    )


def test_participants_come_from_meet_when_registered() -> None:
    timeline = _timeline_with_speakers("Ana Ocr", "Beto")
    assert pipeline.meeting_participants(["Carla", "Ana", "Carla"], timeline) == ["Ana", "Carla"]


def test_participants_fall_back_to_who_spoke() -> None:
    # web-videos: no participant list, but the speaker panel names who spoke.
    timeline = _timeline_with_speakers("Beto", "Ana", "Desconocido", "Beto")
    assert pipeline.meeting_participants([], timeline) == ["Ana", "Beto"]


def test_meeting_row_uses_speakers_when_participants_json_is_empty(data_dir: Path) -> None:
    folder = pipeline.meeting_folder(data_dir, "sim-2611")
    (folder / "participants.json").write_text('{"participants": []}', encoding="utf-8")
    timeline = pipeline.read_timeline(data_dir, "sim-2611")
    spoke = {e.speaker for e in timeline.events if isinstance(e, VoiceEvent)} - {"Desconocido"}
    row = pipeline.meeting_row(data_dir, "sim-2611", timeline)
    assert row.participants == sorted(spoke)
    assert row.participants  # sim-2611 has named speakers
