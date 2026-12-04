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
from qa_stories.preprocessing.screen_ocr import READER_VERSION
from qa_stories.preprocessing.vision import FrameDescriber

UTC = ZoneInfo("UTC")


@pytest.fixture
def data_dir(tmp_path: Path, dir_sim_2611: Path) -> Path:
    data = tmp_path / "datos"
    pipeline.ingest(SimulatedSource(dir_sim_2611.parent), "sim-2611", data)
    return data


def folder(data_dir: Path) -> Path:
    return data_dir / "meetings" / "sim-2611"


def test_guarda_la_linea_de_tiempo_en_disco(data_dir: Path) -> None:
    result = pipeline.preprocess("sim-2611", data_dir, UTC)

    assert (result.events, result.voice_events, result.screen_events) == (40, 30, 10)
    timeline = Timeline.model_validate_json(result.path.read_text(encoding="utf-8"))
    assert len(timeline.events) == 40


def test_actualiza_el_estado(data_dir: Path) -> None:
    pipeline.preprocess("sim-2611", data_dir, UTC)
    state = pipeline.read_state(folder(data_dir), "sim-2611")
    assert "preprocesamiento" in state.steps
    assert pipeline.TIMELINE_FILE in state.files


def test_reprocesar_no_cambia_nada(data_dir: Path) -> None:
    primera = pipeline.preprocess("sim-2611", data_dir, UTC)
    antes = primera.path.stat().st_mtime_ns
    segunda = pipeline.preprocess("sim-2611", data_dir, UTC)
    assert not primera.unchanged
    assert segunda.unchanged
    assert segunda.path.stat().st_mtime_ns == antes


class ExtractorQueFalla(FrameExtractor):
    def extract(self, video: Path, meeting_folder: Path) -> list[ExtractedFrame]:
        raise AssertionError("con frames.json no se debe extraer nada (RF-04)")


class DescriptorQueFalla(FrameDescriber):
    def describe(self, frame: ExtractedFrame, meeting_folder: Path) -> ScreenEvent:
        raise AssertionError("con frames.json no se debe llamar a visión")


def test_con_frames_json_no_usa_extractor_ni_vision(data_dir: Path) -> None:
    (folder(data_dir) / VIDEO_FILE).write_bytes(b"video")
    result = pipeline.preprocess(
        "sim-2611", data_dir, UTC, ExtractorQueFalla(), DescriptorQueFalla()
    )
    assert result.screen_events == 10


class ExtractorFalso(FrameExtractor):
    def extract(self, video: Path, meeting_folder: Path) -> list[ExtractedFrame]:
        return [ExtractedFrame(t="00:00:50", frame="frames/sim-2611/0050.png")]


class DescriptorFalso(FrameDescriber):
    def describe(self, frame: ExtractedFrame, meeting_folder: Path) -> ScreenEvent:
        return ScreenEvent(t=frame.t, frame=frame.frame, description="Jira", visible_ids=[])


def test_sin_frames_json_usa_extractor_y_vision(data_dir: Path) -> None:
    (folder(data_dir) / FRAMES_FILE).unlink()
    (folder(data_dir) / VIDEO_FILE).write_bytes(b"video")
    result = pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorFalso(), DescriptorFalso())
    assert result.screen_events == 1


class CountingDescriber(DescriptorFalso):
    def __init__(self) -> None:
        self.calls = 0

    def describe(self, frame: ExtractedFrame, meeting_folder: Path) -> ScreenEvent:
        self.calls += 1
        return super().describe(frame, meeting_folder)


def test_screens_are_reused_unless_forced(data_dir: Path) -> None:
    (folder(data_dir) / FRAMES_FILE).unlink()
    (folder(data_dir) / VIDEO_FILE).write_bytes(b"video")
    describer = CountingDescriber()

    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorFalso(), describer)
    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorFalso(), describer)
    assert describer.calls == 1  # screens.json reused for the same video

    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorFalso(), describer, force=True)
    assert describer.calls == 2


def test_screens_are_read_again_when_the_reading_rules_change(data_dir: Path) -> None:
    (folder(data_dir) / FRAMES_FILE).unlink()
    (folder(data_dir) / VIDEO_FILE).write_bytes(b"video")
    describer = CountingDescriber()
    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorFalso(), describer)

    # A screens.json written by older rules, before reader_version existed.
    path = folder(data_dir) / pipeline.SCREEN_FILE
    saved = pipeline.ScreenDetection.model_validate_json(path.read_bytes())
    path.write_text(saved.model_dump_json(exclude={"reader_version"}), encoding="utf-8")

    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorFalso(), describer)

    assert describer.calls == 2
    reread = pipeline.ScreenDetection.model_validate_json(path.read_bytes())
    assert reread.reader_version == READER_VERSION


class VisionLikeDescriber(CountingDescriber):
    @property
    def name(self) -> str:
        return "vision:otro/modelo"


def test_a_new_reader_describes_the_saved_frames_without_extracting(data_dir: Path) -> None:
    (folder(data_dir) / FRAMES_FILE).unlink()
    (folder(data_dir) / VIDEO_FILE).write_bytes(b"video")
    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorFalso(), CountingDescriber())
    frame = folder(data_dir) / "frames/sim-2611/0050.png"
    frame.parent.mkdir(parents=True, exist_ok=True)
    frame.write_bytes(b"png")
    vision = VisionLikeDescriber()

    # OCR -> vision: same video and frames on disk, so only the description is redone.
    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorQueFalla(), vision)

    assert vision.calls == 1
    saved = pipeline.ScreenDetection.model_validate_json(
        (folder(data_dir) / pipeline.SCREEN_FILE).read_bytes()
    )
    assert saved.describer == "vision:otro/modelo"
    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorQueFalla(), vision)
    assert vision.calls == 1  # and then reused


def test_a_new_reader_extracts_again_when_the_frames_are_gone(data_dir: Path) -> None:
    (folder(data_dir) / FRAMES_FILE).unlink()
    (folder(data_dir) / VIDEO_FILE).write_bytes(b"video")
    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorFalso(), CountingDescriber())
    vision = VisionLikeDescriber()

    pipeline.preprocess("sim-2611", data_dir, UTC, ExtractorFalso(), vision)

    assert vision.calls == 1


def test_video_sin_extractor_queda_sin_pantalla(data_dir: Path) -> None:
    # Antes era un error; ahora una reunión con solo el video arma la línea de
    # tiempo con la voz y espera al extractor de frames para la pantalla.
    (folder(data_dir) / FRAMES_FILE).unlink()
    (folder(data_dir) / VIDEO_FILE).write_bytes(b"video")
    result = pipeline.preprocess("sim-2611", data_dir, UTC)
    assert (result.voice_events, result.screen_events) == (30, 0)


def test_sin_video_ni_frames_queda_solo_voz(data_dir: Path) -> None:
    (folder(data_dir) / FRAMES_FILE).unlink()
    result = pipeline.preprocess("sim-2611", data_dir, UTC)
    assert (result.voice_events, result.screen_events) == (30, 0)


def test_reunion_no_ingerida(tmp_path: Path) -> None:
    with pytest.raises(MeetingNotFound, match="qa ingest"):
        pipeline.preprocess("sim-2611", tmp_path / "vacio", UTC)


# --- CLI -----------------------------------------------------------------------------

runner = CliRunner()


def test_cli_preprocesar(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(data_dir))
    result = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert result.exit_code == 0, result.output
    assert "40 eventos (30 de voz, 10 de pantalla)" in result.stdout


def test_cli_preprocesar_sin_ingesta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path))
    result = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert result.exit_code == 1
    assert "qa ingest" in result.stderr


def test_cli_preprocesar_video_sin_extractor(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (folder(data_dir) / FRAMES_FILE).unlink()
    (folder(data_dir) / VIDEO_FILE).write_bytes(b"video")
    monkeypatch.setenv("QA_DIR_DATOS", str(data_dir))
    result = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert result.exit_code == 0, result.output
    assert "30 eventos (30 de voz, 0 de pantalla)" in result.stdout


def test_cli_preprocesar_datos_corruptos(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (folder(data_dir) / FRAMES_FILE).write_text("[{}]", encoding="utf-8")
    monkeypatch.setenv("QA_DIR_DATOS", str(data_dir))
    result = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert result.exit_code == 1
    assert "formato esperado" in result.stderr
