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
from qa_stories.config import Configuracion
from qa_stories.domain.models import Timeline
from qa_stories.ingestion.base import FRAMES_FILE, TRANSCRIPT_FILE, VIDEO_FILE
from qa_stories.ingestion.simulated import SimulatedSource
from qa_stories.preprocessing.audio import AudioBlock, BlockLimits
from qa_stories.preprocessing.local_transcription import LocalTranscriber
from qa_stories.preprocessing.timeline import UNKNOWN_SPEAKER
from qa_stories.preprocessing.transcription import TranscribedSegment, Transcriber

UTC = ZoneInfo("UTC")
LIMITES = BlockLimits(max_seconds=600, max_bytes=20 * 1024 * 1024, overlap_seconds=10)


class TranscriptorFalso(Transcriber):
    """Devuelve dos frases por bloque y cuenta cuántas veces lo llamaron."""

    def __init__(self, model: str = "falso") -> None:
        self._modelo = model
        self.llamadas = 0

    @property
    def model(self) -> str:
        return self._modelo

    def transcribe(self, audio: Path) -> list[TranscribedSegment]:
        self.llamadas += 1
        return [
            TranscribedSegment(start_s=2.4, end_s=5, text=" La historia veinte."),
            TranscribedSegment(start_s=65.9, end_s=70, text="El botón de pagar."),
        ]


@pytest.fixture
def dir_datos(tmp_path: Path, dir_sim_2611: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """sim-2611 ingerida, pero como si Meet no hubiera dejado transcript ni frames."""
    data = tmp_path / "datos"
    pipeline.ingerir(SimulatedSource(dir_sim_2611.parent), "sim-2611", data)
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


def folder(dir_datos: Path) -> Path:
    return dir_datos / "meetings" / "sim-2611"


def _preprocesar(dir_datos: Path, transcriptor: Transcriber | None) -> Timeline:
    result = pipeline.preprocesar(
        "sim-2611", dir_datos, UTC, transcriptor=transcriptor, limites=LIMITES
    )
    return Timeline.model_validate_json(result.ruta.read_text(encoding="utf-8"))


def test_sin_transcript_transcribe_el_video(dir_datos: Path) -> None:
    timeline = _preprocesar(dir_datos, TranscriptorFalso())

    assert [(e.t, e.type, e.speaker, e.text) for e in timeline.events] == [  # type: ignore[union-attr]
        ("00:00:02", "voice", UNKNOWN_SPEAKER, "La historia veinte."),
        ("00:01:05", "voice", UNKNOWN_SPEAKER, "El botón de pagar."),
    ]
    assert (folder(dir_datos) / pipeline.TRANSCRIPTION_FILE).is_file()
    estado = pipeline.leer_estado(folder(dir_datos), "sim-2611")
    assert "transcripcion" in estado.steps


def test_con_transcript_de_meet_no_transcribe(dir_datos: Path, dir_sim_2611: Path) -> None:
    (folder(dir_datos) / TRANSCRIPT_FILE).write_bytes((dir_sim_2611 / TRANSCRIPT_FILE).read_bytes())
    transcriptor = TranscriptorFalso()

    timeline = _preprocesar(dir_datos, transcriptor)

    assert transcriptor.llamadas == 0
    assert len(timeline.events) == 30


def test_la_segunda_vez_reutiliza_la_transcripcion(dir_datos: Path) -> None:
    transcriptor = TranscriptorFalso()
    primera = _preprocesar(dir_datos, transcriptor)

    segunda = _preprocesar(dir_datos, transcriptor)

    assert transcriptor.llamadas == 1
    assert segunda == primera


def test_otro_video_se_vuelve_a_transcribir(dir_datos: Path) -> None:
    transcriptor = TranscriptorFalso()
    _preprocesar(dir_datos, transcriptor)
    (folder(dir_datos) / VIDEO_FILE).write_bytes(b"video v2")

    _preprocesar(dir_datos, transcriptor)

    assert transcriptor.llamadas == 2


def test_otro_modelo_se_vuelve_a_transcribir(dir_datos: Path) -> None:
    _preprocesar(dir_datos, TranscriptorFalso("small"))
    otro = TranscriptorFalso("medium")

    _preprocesar(dir_datos, otro)

    assert otro.llamadas == 1


def test_sin_transcriptor_explica_que_variable_falta(dir_datos: Path) -> None:
    with pytest.raises(pipeline.PreprocesamientoNoDisponible, match="QA_MODELO_TRANSCRIPCION"):
        _preprocesar(dir_datos, None)


def test_sin_transcript_ni_video_queda_sin_voz(dir_datos: Path) -> None:
    (folder(dir_datos) / VIDEO_FILE).unlink()

    assert _preprocesar(dir_datos, TranscriptorFalso()).events == []


# --- CLI -----------------------------------------------------------------------------

runner = CliRunner()


def test_crear_transcriptor_sin_modelo_devuelve_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QA_MODELO_TRANSCRIPCION", raising=False)
    assert cli.crear_transcriptor(Configuracion(_env_file=None)) is None  # type: ignore[call-arg]


def test_crear_transcriptor_local_sin_cargar_el_modelo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MODELO_TRANSCRIPCION", "small")
    transcriptor = cli.crear_transcriptor(Configuracion(_env_file=None))  # type: ignore[call-arg]
    assert isinstance(transcriptor, LocalTranscriber)
    assert transcriptor.model == "small"


def test_limites_bloque_pasa_megas_a_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MAX_MB_BLOQUE", "5")
    limits = cli.limites_bloque(Configuracion(_env_file=None))  # type: ignore[call-arg]
    assert limits.max_bytes == 5 * 1024 * 1024


def test_cli_preprocesar_transcribe_el_video(
    dir_datos: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    monkeypatch.setattr(cli, "crear_transcriptor", lambda config: TranscriptorFalso())

    result = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])

    assert result.exit_code == 0, result.output
    assert "2 eventos (2 de voz, 0 de pantalla)" in result.stdout


def test_cli_preprocesar_sin_modelo_de_transcripcion(
    dir_datos: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    monkeypatch.setattr(cli, "crear_transcriptor", lambda config: None)

    result = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])

    assert result.exit_code == 2
    assert "QA_MODELO_TRANSCRIPCION" in result.stderr
