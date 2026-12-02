"""RF-04 a RF-06: paso de preprocesamiento sobre una reunión ingerida."""

from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from typer.testing import CliRunner

from qa_stories import pipeline
from qa_stories.cli import app
from qa_stories.domain.models import ScreenEvent, Timeline
from qa_stories.ingestion.base import FRAMES_FILE, VIDEO_FILE, MeetingNotFound
from qa_stories.ingestion.simulated import SimulatedSource
from qa_stories.preprocessing.frames import ExtractedFrame, FrameExtractor
from qa_stories.preprocessing.vision import FrameDescriber

UTC = ZoneInfo("UTC")


@pytest.fixture
def dir_datos(tmp_path: Path, dir_sim_2611: Path) -> Path:
    data = tmp_path / "datos"
    pipeline.ingerir(SimulatedSource(dir_sim_2611.parent), "sim-2611", data)
    return data


def carpeta(dir_datos: Path) -> Path:
    return dir_datos / "meetings" / "sim-2611"


def test_guarda_la_linea_de_tiempo_en_disco(dir_datos: Path) -> None:
    resultado = pipeline.preprocesar("sim-2611", dir_datos, UTC)

    assert (resultado.events, resultado.eventos_voz, resultado.eventos_pantalla) == (40, 30, 10)
    timeline = Timeline.model_validate_json(resultado.ruta.read_text(encoding="utf-8"))
    assert len(timeline.events) == 40


def test_actualiza_el_estado(dir_datos: Path) -> None:
    pipeline.preprocesar("sim-2611", dir_datos, UTC)
    estado = pipeline.leer_estado(carpeta(dir_datos), "sim-2611")
    assert "preprocesamiento" in estado.steps
    assert pipeline.TIMELINE_FILE in estado.archivos


def test_reprocesar_no_cambia_nada(dir_datos: Path) -> None:
    primera = pipeline.preprocesar("sim-2611", dir_datos, UTC)
    antes = primera.ruta.stat().st_mtime_ns
    segunda = pipeline.preprocesar("sim-2611", dir_datos, UTC)
    assert not primera.sin_cambios
    assert segunda.sin_cambios
    assert segunda.ruta.stat().st_mtime_ns == antes


class ExtractorQueFalla(FrameExtractor):
    def extract(self, video: Path, carpeta_reunion: Path) -> list[ExtractedFrame]:
        raise AssertionError("con frames.json no se debe extraer nada (RF-04)")


class DescriptorQueFalla(FrameDescriber):
    def describe(self, frame: ExtractedFrame, carpeta_reunion: Path) -> ScreenEvent:
        raise AssertionError("con frames.json no se debe llamar a visión")


def test_con_frames_json_no_usa_extractor_ni_vision(dir_datos: Path) -> None:
    (carpeta(dir_datos) / VIDEO_FILE).write_bytes(b"video")
    resultado = pipeline.preprocesar(
        "sim-2611", dir_datos, UTC, ExtractorQueFalla(), DescriptorQueFalla()
    )
    assert resultado.eventos_pantalla == 10


class ExtractorFalso(FrameExtractor):
    def extract(self, video: Path, carpeta_reunion: Path) -> list[ExtractedFrame]:
        return [ExtractedFrame(t="00:00:50", frame="frames/sim-2611/0050.png")]


class DescriptorFalso(FrameDescriber):
    def describe(self, frame: ExtractedFrame, carpeta_reunion: Path) -> ScreenEvent:
        return ScreenEvent(t=frame.t, frame=frame.frame, description="Jira", visible_ids=[])


def test_sin_frames_json_usa_extractor_y_vision(dir_datos: Path) -> None:
    (carpeta(dir_datos) / FRAMES_FILE).unlink()
    (carpeta(dir_datos) / VIDEO_FILE).write_bytes(b"video")
    resultado = pipeline.preprocesar(
        "sim-2611", dir_datos, UTC, ExtractorFalso(), DescriptorFalso()
    )
    assert resultado.eventos_pantalla == 1


def test_video_sin_extractor_queda_sin_pantalla(dir_datos: Path) -> None:
    # Antes era un error; ahora una reunión con solo el video arma la línea de
    # tiempo con la voz y espera al extractor de frames para la pantalla.
    (carpeta(dir_datos) / FRAMES_FILE).unlink()
    (carpeta(dir_datos) / VIDEO_FILE).write_bytes(b"video")
    resultado = pipeline.preprocesar("sim-2611", dir_datos, UTC)
    assert (resultado.eventos_voz, resultado.eventos_pantalla) == (30, 0)


def test_sin_video_ni_frames_queda_solo_voz(dir_datos: Path) -> None:
    (carpeta(dir_datos) / FRAMES_FILE).unlink()
    resultado = pipeline.preprocesar("sim-2611", dir_datos, UTC)
    assert (resultado.eventos_voz, resultado.eventos_pantalla) == (30, 0)


def test_reunion_no_ingerida(tmp_path: Path) -> None:
    with pytest.raises(MeetingNotFound, match="qa ingest"):
        pipeline.preprocesar("sim-2611", tmp_path / "vacio", UTC)


# --- CLI -----------------------------------------------------------------------------

runner = CliRunner()


def test_cli_preprocesar(dir_datos: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    resultado = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 0, resultado.output
    assert "40 eventos (30 de voz, 10 de pantalla)" in resultado.stdout


def test_cli_preprocesar_sin_ingesta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path))
    resultado = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 1
    assert "qa ingest" in resultado.stderr


def test_cli_preprocesar_video_sin_extractor(
    dir_datos: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (carpeta(dir_datos) / FRAMES_FILE).unlink()
    (carpeta(dir_datos) / VIDEO_FILE).write_bytes(b"video")
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    resultado = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 0, resultado.output
    assert "30 eventos (30 de voz, 0 de pantalla)" in resultado.stdout


def test_cli_preprocesar_datos_corruptos(dir_datos: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (carpeta(dir_datos) / FRAMES_FILE).write_text("[{}]", encoding="utf-8")
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    resultado = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 1
    assert "formato esperado" in resultado.stderr
