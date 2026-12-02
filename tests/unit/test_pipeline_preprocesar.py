"""RF-04 a RF-06: paso de preprocesamiento sobre una reunión ingerida."""

from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from typer.testing import CliRunner

from qa_historias import pipeline
from qa_historias.cli import app
from qa_historias.dominio.modelos import EventoPantalla, LineaDeTiempo
from qa_historias.ingesta.base import ARCHIVO_FRAMES, ARCHIVO_VIDEO, ReunionNoEncontrada
from qa_historias.ingesta.simulada import FuenteSimulada
from qa_historias.preprocesamiento.frames import ExtractorDeFrames, FrameExtraido
from qa_historias.preprocesamiento.vision import DescriptorDeFrames

UTC = ZoneInfo("UTC")


@pytest.fixture
def dir_datos(tmp_path: Path, dir_sim_2611: Path) -> Path:
    datos = tmp_path / "datos"
    pipeline.ingerir(FuenteSimulada(dir_sim_2611.parent), "sim-2611", datos)
    return datos


def carpeta(dir_datos: Path) -> Path:
    return dir_datos / "reuniones" / "sim-2611"


def test_guarda_la_linea_de_tiempo_en_disco(dir_datos: Path) -> None:
    resultado = pipeline.preprocesar("sim-2611", dir_datos, UTC)

    assert (resultado.eventos, resultado.eventos_voz, resultado.eventos_pantalla) == (40, 30, 10)
    linea = LineaDeTiempo.model_validate_json(resultado.ruta.read_text(encoding="utf-8"))
    assert len(linea.eventos) == 40


def test_actualiza_el_estado(dir_datos: Path) -> None:
    pipeline.preprocesar("sim-2611", dir_datos, UTC)
    estado = pipeline.leer_estado(carpeta(dir_datos), "sim-2611")
    assert "preprocesamiento" in estado.pasos
    assert pipeline.ARCHIVO_LINEA_TIEMPO in estado.archivos


def test_reprocesar_no_cambia_nada(dir_datos: Path) -> None:
    primera = pipeline.preprocesar("sim-2611", dir_datos, UTC)
    antes = primera.ruta.stat().st_mtime_ns
    segunda = pipeline.preprocesar("sim-2611", dir_datos, UTC)
    assert not primera.sin_cambios
    assert segunda.sin_cambios
    assert segunda.ruta.stat().st_mtime_ns == antes


class ExtractorQueFalla(ExtractorDeFrames):
    def extraer(self, video: Path, carpeta_reunion: Path) -> list[FrameExtraido]:
        raise AssertionError("con frames.json no se debe extraer nada (RF-04)")


class DescriptorQueFalla(DescriptorDeFrames):
    def describir(self, frame: FrameExtraido, carpeta_reunion: Path) -> EventoPantalla:
        raise AssertionError("con frames.json no se debe llamar a visión")


def test_con_frames_json_no_usa_extractor_ni_vision(dir_datos: Path) -> None:
    (carpeta(dir_datos) / ARCHIVO_VIDEO).write_bytes(b"video")
    resultado = pipeline.preprocesar(
        "sim-2611", dir_datos, UTC, ExtractorQueFalla(), DescriptorQueFalla()
    )
    assert resultado.eventos_pantalla == 10


class ExtractorFalso(ExtractorDeFrames):
    def extraer(self, video: Path, carpeta_reunion: Path) -> list[FrameExtraido]:
        return [FrameExtraido(t="00:00:50", frame="frames/sim-2611/0050.png")]


class DescriptorFalso(DescriptorDeFrames):
    def describir(self, frame: FrameExtraido, carpeta_reunion: Path) -> EventoPantalla:
        return EventoPantalla(t=frame.t, frame=frame.frame, descripcion="Jira", ids_visibles=[])


def test_sin_frames_json_usa_extractor_y_vision(dir_datos: Path) -> None:
    (carpeta(dir_datos) / ARCHIVO_FRAMES).unlink()
    (carpeta(dir_datos) / ARCHIVO_VIDEO).write_bytes(b"video")
    resultado = pipeline.preprocesar(
        "sim-2611", dir_datos, UTC, ExtractorFalso(), DescriptorFalso()
    )
    assert resultado.eventos_pantalla == 1


def test_video_sin_extractor_queda_sin_pantalla(dir_datos: Path) -> None:
    # Antes era un error; ahora una reunión con solo el video arma la línea de
    # tiempo con la voz y espera al extractor de frames para la pantalla.
    (carpeta(dir_datos) / ARCHIVO_FRAMES).unlink()
    (carpeta(dir_datos) / ARCHIVO_VIDEO).write_bytes(b"video")
    resultado = pipeline.preprocesar("sim-2611", dir_datos, UTC)
    assert (resultado.eventos_voz, resultado.eventos_pantalla) == (30, 0)


def test_sin_video_ni_frames_queda_solo_voz(dir_datos: Path) -> None:
    (carpeta(dir_datos) / ARCHIVO_FRAMES).unlink()
    resultado = pipeline.preprocesar("sim-2611", dir_datos, UTC)
    assert (resultado.eventos_voz, resultado.eventos_pantalla) == (30, 0)


def test_reunion_no_ingerida(tmp_path: Path) -> None:
    with pytest.raises(ReunionNoEncontrada, match="qa ingest"):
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
    (carpeta(dir_datos) / ARCHIVO_FRAMES).unlink()
    (carpeta(dir_datos) / ARCHIVO_VIDEO).write_bytes(b"video")
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    resultado = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 0, resultado.output
    assert "30 eventos (30 de voz, 0 de pantalla)" in resultado.stdout


def test_cli_preprocesar_datos_corruptos(dir_datos: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (carpeta(dir_datos) / ARCHIVO_FRAMES).write_text("[{}]", encoding="utf-8")
    monkeypatch.setenv("QA_DIR_DATOS", str(dir_datos))
    resultado = runner.invoke(app, ["preprocesar", "--reunion", "sim-2611"])
    assert resultado.exit_code == 1
    assert "formato esperado" in resultado.stderr
