"""RF-06: reunión sin transcript de Meet → la voz sale del audio del video.

Sin ffmpeg ni Whisper: ``preparar_audio`` se reemplaza por bloques falsos y el
transcriptor responde un guion. Lo que se prueba es la decisión del pipeline
(cuándo transcribir, cuándo reutilizar) y que el resultado llegue a la línea
de tiempo.
"""

from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from typer.testing import CliRunner

from qa_stories import cli, pipeline
from qa_stories.cli import app
from qa_stories.config import Settings
from qa_stories.domain.models import Timeline
from qa_stories.ingestion.base import FRAMES_FILE, TRANSCRIPT_FILE, VIDEO_FILE
from qa_stories.ingestion.simulated import SimulatedSource
from qa_stories.preprocessing.audio import AudioBlock, BlockLimits
from qa_stories.preprocessing.local_transcription import LocalTranscriber
from qa_stories.preprocessing.speakers import Gray, NameReader, SpeakerSpan
from qa_stories.preprocessing.timeline import UNKNOWN_SPEAKER
from qa_stories.preprocessing.transcription import TranscribedSegment, Transcriber

UTC = ZoneInfo("UTC")
LIMITES = BlockLimits(max_seconds=600, max_bytes=20 * 1024 * 1024, overlap_seconds=10)


class TranscriptorFalso(Transcriber):
    """Devuelve dos frases por bloque y cuenta cuántas veces lo llamaron."""

    def __init__(self, model: str = "falso") -> None:
        self._model = model
        self.llamadas = 0

    @property
    def model(self) -> str:
        return self._model

    def transcribe(self, audio: Path) -> list[TranscribedSegment]:
        self.llamadas += 1
        return [
            TranscribedSegment(start_s=2.4, end_s=5, text=" La historia veinte."),
            TranscribedSegment(start_s=65.9, end_s=70, text="El botón de pagar."),
        ]


@pytest.fixture
def data_dir(tmp_path: Path, dir_sim_2611: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """sim-2611 ingerida, pero como si Meet no hubiera dejado transcript ni frames."""
    data = tmp_path / "datos"
    pipeline.ingest(SimulatedSource(dir_sim_2611.parent), "sim-2611", data)
    meeting = data / "meetings" / "sim-2611"
    (meeting / TRANSCRIPT_FILE).write_text("{}", encoding="utf-8")
    (meeting / FRAMES_FILE).unlink()
    (meeting / VIDEO_FILE).write_bytes(b"video v1")

    def preparar_audio_falso(
        video: Path, meeting_folder: Path, limits: BlockLimits
    ) -> list[AudioBlock]:
        return [AudioBlock(path=meeting_folder / "audio.ogg", start_s=0, end_s=120)]

    monkeypatch.setattr(pipeline, "prepare_audio", preparar_audio_falso)
    return data


def folder(data_dir: Path) -> Path:
    return data_dir / "meetings" / "sim-2611"


def _preprocesar(data_dir: Path, transcriber: Transcriber | None) -> Timeline:
    result = pipeline.preprocess("sim-2611", data_dir, UTC, transcriber=transcriber, limits=LIMITES)
    return Timeline.model_validate_json(result.path.read_text(encoding="utf-8"))


def test_sin_transcript_transcribe_el_video(data_dir: Path) -> None:
    timeline = _preprocesar(data_dir, TranscriptorFalso())

    assert [(e.t, e.type, e.speaker, e.text) for e in timeline.events] == [  # type: ignore[union-attr]
        ("00:00:02", "voice", UNKNOWN_SPEAKER, "La historia veinte."),
        ("00:01:05", "voice", UNKNOWN_SPEAKER, "El botón de pagar."),
    ]
    assert (folder(data_dir) / pipeline.TRANSCRIPTION_FILE).is_file()
    state = pipeline.read_state(folder(data_dir), "sim-2611")
    assert "transcripcion" in state.steps


def test_con_transcript_de_meet_no_transcribe(data_dir: Path, dir_sim_2611: Path) -> None:
    (folder(data_dir) / TRANSCRIPT_FILE).write_bytes((dir_sim_2611 / TRANSCRIPT_FILE).read_bytes())
    transcriber = TranscriptorFalso()

    timeline = _preprocesar(data_dir, transcriber)

    assert transcriber.llamadas == 0
    assert len(timeline.events) == 30


def test_la_segunda_vez_reutiliza_la_transcripcion(data_dir: Path) -> None:
    transcriber = TranscriptorFalso()
    primera = _preprocesar(data_dir, transcriber)

    segunda = _preprocesar(data_dir, transcriber)

    assert transcriber.llamadas == 1
    assert segunda == primera


def test_force_transcribes_again_with_the_same_video_and_model(data_dir: Path) -> None:
    transcriber = TranscriptorFalso()
    _preprocesar(data_dir, transcriber)

    pipeline.preprocess(
        "sim-2611", data_dir, UTC, transcriber=transcriber, limits=LIMITES, force=True
    )

    assert transcriber.llamadas == 2


def test_otro_video_se_vuelve_a_transcribir(data_dir: Path) -> None:
    transcriber = TranscriptorFalso()
    _preprocesar(data_dir, transcriber)
    (folder(data_dir) / VIDEO_FILE).write_bytes(b"video v2")

    _preprocesar(data_dir, transcriber)

    assert transcriber.llamadas == 2


def test_otro_modelo_se_vuelve_a_transcribir(data_dir: Path) -> None:
    _preprocesar(data_dir, TranscriptorFalso("small"))
    otro = TranscriptorFalso("medium")

    _preprocesar(data_dir, otro)

    assert otro.llamadas == 1


def test_sin_transcriptor_explica_que_variable_falta(data_dir: Path) -> None:
    with pytest.raises(pipeline.PreprocessingUnavailable, match="QA_MODELO_TRANSCRIPCION"):
        _preprocesar(data_dir, None)


def test_sin_transcript_ni_video_queda_sin_voz(data_dir: Path) -> None:
    (folder(data_dir) / VIDEO_FILE).unlink()

    assert _preprocesar(data_dir, TranscriptorFalso()).events == []


# --- CLI -----------------------------------------------------------------------------

runner = CliRunner()


def test_crear_transcriptor_sin_modelo_devuelve_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QA_MODELO_TRANSCRIPCION", raising=False)
    assert cli.create_transcriber(Settings(_env_file=None)) is None  # type: ignore[call-arg]


def test_crear_transcriptor_local_sin_cargar_el_modelo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MODELO_TRANSCRIPCION", "small")
    transcriber = cli.create_transcriber(Settings(_env_file=None))  # type: ignore[call-arg]
    assert isinstance(transcriber, LocalTranscriber)
    assert transcriber.model == "small"


def test_limites_bloque_pasa_megas_a_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MAX_MB_BLOQUE", "5")
    limits = cli.block_limits(Settings(_env_file=None))  # type: ignore[call-arg]
    assert limits.max_bytes == 5 * 1024 * 1024


def test_cli_preprocesar_transcribe_el_video(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(data_dir))
    monkeypatch.setattr(cli, "create_transcriber", lambda config: TranscriptorFalso())

    result = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])

    assert result.exit_code == 0, result.output
    assert "2 eventos (2 de voz, 0 de pantalla)" in result.stdout


def test_cli_preprocesar_sin_modelo_de_transcripcion(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(data_dir))
    monkeypatch.setattr(cli, "create_transcriber", lambda config: None)

    result = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])

    assert result.exit_code == 2
    assert "QA_MODELO_TRANSCRIPCION" in result.stderr


# --- Speakers from the Meet panel ---------------------------------------------------


class FixedReader(NameReader):
    def read(self, image: Gray) -> str | None:  # never called: detect_speakers is replaced
        raise AssertionError


def test_transcribed_phrases_get_the_speaker_from_the_panel(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []

    def fake_detect(video: Path, reader: NameReader) -> list[SpeakerSpan]:
        calls.append(video)
        return [
            SpeakerSpan(start_s=0, end_s=60, name="Laura"),
            SpeakerSpan(start_s=60, end_s=200, name="Andrés"),
        ]

    monkeypatch.setattr(pipeline, "detect_speakers", fake_detect)

    def run() -> Timeline:
        result = pipeline.preprocess(
            "sim-2611", data_dir, UTC, transcriber=TranscriptorFalso(), limits=LIMITES,
            speaker_reader=FixedReader(),
        )  # fmt: skip
        return Timeline.model_validate_json(result.path.read_text(encoding="utf-8"))

    first = run()
    second = run()

    assert [e.speaker for e in first.events] == ["Laura", "Andrés"]  # type: ignore[union-attr]
    assert second == first
    assert len(calls) == 1  # speakers.json reused for the same video
    assert (folder(data_dir) / pipeline.SPEAKERS_FILE).is_file()


def test_panel_that_cannot_be_read_does_not_stop_the_timeline(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(video: Path, reader: NameReader) -> list[SpeakerSpan]:
        raise RuntimeError("layout desconocido")

    monkeypatch.setattr(pipeline, "detect_speakers", broken)

    result = pipeline.preprocess(
        "sim-2611", data_dir, UTC, transcriber=TranscriptorFalso(), limits=LIMITES,
        speaker_reader=FixedReader(),
    )  # fmt: skip

    assert result.voice_events == 2


def test_force_reads_the_speaker_panel_again(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []

    def fake_detect(video: Path, reader: NameReader) -> list[SpeakerSpan]:
        calls.append(video)
        return [SpeakerSpan(start_s=0, end_s=200, name="Laura")]

    monkeypatch.setattr(pipeline, "detect_speakers", fake_detect)
    for force in (False, True):
        pipeline.preprocess(
            "sim-2611", data_dir, UTC, transcriber=TranscriptorFalso(), limits=LIMITES,
            speaker_reader=FixedReader(), force=force,
        )  # fmt: skip

    assert len(calls) == 2


def test_cli_preprocesar_forzar_starts_from_scratch(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(data_dir))
    transcriber = TranscriptorFalso()
    monkeypatch.setattr(cli, "create_transcriber", lambda config: transcriber)

    for args in ([], ["--forzar"]):
        result = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611", *args])
        assert result.exit_code == 0, result.output

    assert transcriber.llamadas == 2
