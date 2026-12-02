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

from qa_historias import cli, pipeline
from qa_historias.cli import app
from qa_historias.config import Configuracion
from qa_historias.dominio.modelos import LineaDeTiempo
from qa_historias.ingesta.base import ARCHIVO_FRAMES, ARCHIVO_TRANSCRIPT, ARCHIVO_VIDEO
from qa_historias.ingesta.simulada import FuenteSimulada
from qa_historias.preprocesamiento.audio import BloqueAudio, LimitesBloque
from qa_historias.preprocesamiento.linea_tiempo import HABLANTE_DESCONOCIDO
from qa_historias.preprocesamiento.transcripcion import SegmentoTranscrito, Transcriptor
from qa_historias.preprocesamiento.transcripcion_local import TranscriptorLocal

UTC = ZoneInfo("UTC")
LIMITES = LimitesBloque(max_segundos=600, max_bytes=20 * 1024 * 1024, solape_segundos=10)


class TranscriptorFalso(Transcriptor):
    """Devuelve dos frases por bloque y cuenta cuántas veces lo llamaron."""

    def __init__(self, modelo: str = "falso") -> None:
        self._modelo = modelo
        self.llamadas = 0

    @property
    def modelo(self) -> str:
        return self._modelo

    def transcribir(self, audio: Path) -> list[SegmentoTranscrito]:
        self.llamadas += 1
        return [
            SegmentoTranscrito(inicio_s=2.4, fin_s=5, texto=" La historia veinte."),
            SegmentoTranscrito(inicio_s=65.9, fin_s=70, texto="El botón de pagar."),
        ]


@pytest.fixture
def dir_datos(tmp_path: Path, dir_sim_2611: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """sim-2611 ingerida, pero como si Meet no hubiera dejado transcript ni frames."""
    datos = tmp_path / "datos"
    pipeline.ingerir(FuenteSimulada(dir_sim_2611.parent), "sim-2611", datos)
    reunion = datos / "reuniones" / "sim-2611"
    (reunion / ARCHIVO_TRANSCRIPT).write_text("{}", encoding="utf-8")
    (reunion / ARCHIVO_FRAMES).unlink()
    (reunion / ARCHIVO_VIDEO).write_bytes(b"video v1")

    def preparar_audio_falso(
        video: Path, carpeta_reunion: Path, limites: LimitesBloque
    ) -> list[BloqueAudio]:
        return [BloqueAudio(ruta=carpeta_reunion / "audio.ogg", inicio_s=0, fin_s=120)]

    monkeypatch.setattr(pipeline, "preparar_audio", preparar_audio_falso)
    return datos


def carpeta(dir_datos: Path) -> Path:
    return dir_datos / "reuniones" / "sim-2611"


def _preprocesar(dir_datos: Path, transcriptor: Transcriptor | None) -> LineaDeTiempo:
    resultado = pipeline.preprocesar(
        "sim-2611", dir_datos, UTC, transcriptor=transcriptor, limites=LIMITES
    )
    return LineaDeTiempo.model_validate_json(resultado.ruta.read_text(encoding="utf-8"))


def test_sin_transcript_transcribe_el_video(dir_datos: Path) -> None:
    linea = _preprocesar(dir_datos, TranscriptorFalso())

    assert [(e.t, e.tipo, e.hablante, e.texto) for e in linea.eventos] == [  # type: ignore[union-attr]
        ("00:00:02", "voz", HABLANTE_DESCONOCIDO, "La historia veinte."),
        ("00:01:05", "voz", HABLANTE_DESCONOCIDO, "El botón de pagar."),
    ]
    assert (carpeta(dir_datos) / pipeline.ARCHIVO_TRANSCRIPCION).is_file()
    estado = pipeline.leer_estado(carpeta(dir_datos), "sim-2611")
    assert "transcripcion" in estado.pasos


def test_con_transcript_de_meet_no_transcribe(dir_datos: Path, dir_sim_2611: Path) -> None:
    (carpeta(dir_datos) / ARCHIVO_TRANSCRIPT).write_bytes(
        (dir_sim_2611 / ARCHIVO_TRANSCRIPT).read_bytes()
    )
    transcriptor = TranscriptorFalso()

    linea = _preprocesar(dir_datos, transcriptor)

    assert transcriptor.llamadas == 0
    assert len(linea.eventos) == 30


def test_la_segunda_vez_reutiliza_la_transcripcion(dir_datos: Path) -> None:
    transcriptor = TranscriptorFalso()
    primera = _preprocesar(dir_datos, transcriptor)

    segunda = _preprocesar(dir_datos, transcriptor)

    assert transcriptor.llamadas == 1
    assert segunda == primera


def test_otro_video_se_vuelve_a_transcribir(dir_datos: Path) -> None:
    transcriptor = TranscriptorFalso()
    _preprocesar(dir_datos, transcriptor)
    (carpeta(dir_datos) / ARCHIVO_VIDEO).write_bytes(b"video v2")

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
    (carpeta(dir_datos) / ARCHIVO_VIDEO).unlink()

    assert _preprocesar(dir_datos, TranscriptorFalso()).eventos == []


# --- CLI -----------------------------------------------------------------------------

runner = CliRunner()


def test_crear_transcriptor_sin_modelo_devuelve_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QA_MODELO_TRANSCRIPCION", raising=False)
    assert cli.crear_transcriptor(Configuracion(_env_file=None)) is None  # type: ignore[call-arg]


def test_crear_transcriptor_local_sin_cargar_el_modelo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MODELO_TRANSCRIPCION", "small")
    transcriptor = cli.crear_transcriptor(Configuracion(_env_file=None))  # type: ignore[call-arg]
    assert isinstance(transcriptor, TranscriptorLocal)
    assert transcriptor.modelo == "small"


def test_limites_bloque_pasa_megas_a_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MAX_MB_BLOQUE", "5")
    limites = cli.limites_bloque(Configuracion(_env_file=None))  # type: ignore[call-arg]
    assert limites.max_bytes == 5 * 1024 * 1024


def test_cli_preprocesar_transcribe_el_video(
    dir_datos: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    monkeypatch.setattr(cli, "crear_transcriptor", lambda config: TranscriptorFalso())

    resultado = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])

    assert resultado.exit_code == 0, resultado.output
    assert "2 eventos (2 de voz, 0 de pantalla)" in resultado.stdout


def test_cli_preprocesar_sin_modelo_de_transcripcion(
    dir_datos: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    monkeypatch.setattr(cli, "crear_transcriptor", lambda config: None)

    resultado = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])

    assert resultado.exit_code == 2
    assert "QA_MODELO_TRANSCRIPCION" in resultado.stderr
