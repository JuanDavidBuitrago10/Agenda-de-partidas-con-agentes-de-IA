"""Audio para transcribir: reglas de corte en bloques y extracción con ffmpeg.

``planear_bloques`` es aritmética pura. Las pruebas con ffmpeg generan un MP4
sintético de unos segundos (tono + color) en ``tmp_path``: nada real entra a
git (RNF-08). Se saltan si ffmpeg no está instalado.
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from qa_historias.preprocesamiento.audio import (
    CARPETA_AUDIO,
    ErrorDeAudio,
    LimitesBloque,
    TramoPlaneado,
    extraer_audio,
    inspeccionar,
    leer_muestras,
    planear_bloques,
    preparar_audio,
)

MB = 1024 * 1024
HOLGADO = LimitesBloque(max_segundos=600, max_bytes=20 * MB, solape_segundos=3)


# --- planear_bloques (sin ffmpeg) -----------------------------------------------------


def test_audio_corto_y_liviano_queda_en_un_solo_bloque() -> None:
    assert planear_bloques(300, 2 * MB, HOLGADO) == [TramoPlaneado(inicio_s=0, fin_s=300)]


def test_audio_largo_se_divide_por_duracion() -> None:
    tramos = planear_bloques(1800, 5 * MB, HOLGADO)  # 30 min, liviano

    assert len(tramos) == 3
    assert [t.inicio_s for t in tramos] == [0, 600, 1200]
    assert [t.fin_s for t in tramos] == [603, 1203, 1800]


def test_audio_pesado_se_divide_por_tamano_aunque_sea_corto() -> None:
    tramos = planear_bloques(400, 50 * MB, HOLGADO)  # 50 MB / 20 MB → 3 bloques

    assert len(tramos) == 3


def test_gana_el_limite_que_exige_mas_bloques() -> None:
    # Por duración pide 2 (1200/600); por tamaño, 4 (70/20).
    assert len(planear_bloques(1200, 70 * MB, HOLGADO)) == 4


def test_bloques_cubren_todo_el_audio_sin_huecos() -> None:
    tramos = planear_bloques(3725.4, 10 * MB, HOLGADO)

    assert tramos[0].inicio_s == 0
    assert tramos[-1].fin_s == 3725.4
    for actual, siguiente in zip(tramos, tramos[1:], strict=False):
        assert actual.fin_s > siguiente.inicio_s  # se solapan: no hay huecos


def test_el_ultimo_bloque_no_lleva_solape_ni_pasa_del_final() -> None:
    tramos = planear_bloques(1200, MB, HOLGADO)

    assert tramos[-1].fin_s == 1200
    assert all(t.fin_s <= 1200 for t in tramos)


def test_bloques_de_igual_duracion_salvo_el_solape() -> None:
    tramos = planear_bloques(1500, MB, HOLGADO)  # 3 bloques de 500 s

    assert [round(t.duracion_s) for t in tramos] == [503, 503, 500]


def test_solape_mayor_que_el_bloque_es_un_error() -> None:
    with pytest.raises(ValueError, match="solape"):
        planear_bloques(100, MB, LimitesBloque(max_segundos=5, max_bytes=MB, solape_segundos=5))


def test_duracion_no_positiva_es_un_error() -> None:
    with pytest.raises(ValueError, match="positiva"):
        planear_bloques(0, MB, HOLGADO)


# --- Con ffmpeg ---------------------------------------------------------------------------

requiere_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe no instalados",
)


def _mp4(ruta: Path, segundos: int, con_audio: bool = True) -> Path:
    comando = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=blue:s=160x120:d={segundos}",
    ]
    if con_audio:
        comando += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={segundos}"]
    comando += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if con_audio:
        comando += ["-c:a", "aac", "-shortest"]
    comando += ["-metadata", "creation_time=2026-11-26T15:00:00Z", str(ruta)]
    subprocess.run(comando, check=True)
    return ruta


@requiere_ffmpeg
def test_inspeccionar_lee_duracion_audio_y_fecha_de_creacion(tmp_path: Path) -> None:
    info = inspeccionar(_mp4(tmp_path / "v.mp4", 4))

    assert info.duracion_s == pytest.approx(4, abs=0.2)
    assert info.tiene_audio
    assert info.creado is not None and info.creado.isoformat() == "2026-11-26T15:00:00+00:00"


@requiere_ffmpeg
def test_extraer_audio_deja_un_archivo_mas_liviano_con_la_misma_duracion(tmp_path: Path) -> None:
    video = _mp4(tmp_path / "v.mp4", 6)

    info = extraer_audio(video, tmp_path / "a.ogg")

    assert (tmp_path / "a.ogg").is_file()
    assert info.duracion_s == pytest.approx(6, abs=0.2)
    assert not info.creado or info.duracion_s > 0
    assert info.tamano_bytes < video.stat().st_size


@requiere_ffmpeg
def test_video_sin_audio_se_rechaza_con_un_mensaje_claro(tmp_path: Path) -> None:
    with pytest.raises(ErrorDeAudio, match="no tiene pista de audio"):
        extraer_audio(_mp4(tmp_path / "mudo.mp4", 2, con_audio=False), tmp_path / "a.ogg")


@requiere_ffmpeg
def test_archivo_inexistente_se_rechaza(tmp_path: Path) -> None:
    with pytest.raises(ErrorDeAudio, match="No existe"):
        inspeccionar(tmp_path / "no-esta.mp4")


@requiere_ffmpeg
def test_preparar_audio_corto_devuelve_un_bloque(tmp_path: Path) -> None:
    bloques = preparar_audio(_mp4(tmp_path / "v.mp4", 5), tmp_path, HOLGADO)

    assert len(bloques) == 1
    assert bloques[0].inicio_s == 0
    assert bloques[0].ruta.parent == tmp_path / CARPETA_AUDIO


@requiere_ffmpeg
def test_preparar_audio_largo_corta_bloques_con_su_desplazamiento(tmp_path: Path) -> None:
    limites = LimitesBloque(max_segundos=4, max_bytes=20 * MB, solape_segundos=1)

    bloques = preparar_audio(_mp4(tmp_path / "v.mp4", 10), tmp_path, limites)

    assert len(bloques) == 3
    # El AAC del MP4 sintético agrega unos milisegundos a los 10 s.
    assert [b.inicio_s for b in bloques] == pytest.approx([0, 10 / 3, 20 / 3], abs=0.05)
    for bloque in bloques:
        duracion_real = inspeccionar(bloque.ruta).duracion_s
        assert duracion_real == pytest.approx(bloque.duracion_s, abs=0.15)


@requiere_ffmpeg
def test_preparar_audio_otra_vez_no_deja_bloques_viejos(tmp_path: Path) -> None:
    video = _mp4(tmp_path / "v.mp4", 10)
    preparar_audio(
        video, tmp_path, LimitesBloque(max_segundos=2, max_bytes=20 * MB, solape_segundos=0)
    )

    preparar_audio(video, tmp_path, HOLGADO)

    assert sorted(p.name for p in (tmp_path / CARPETA_AUDIO).iterdir()) == ["audio.ogg"]


@requiere_ffmpeg
def test_leer_muestras_devuelve_float32_mono_a_16_khz(tmp_path: Path) -> None:
    audio = tmp_path / "a.ogg"
    extraer_audio(_mp4(tmp_path / "v.mp4", 3), audio)

    muestras = leer_muestras(audio)

    assert muestras.dtype == np.float32
    assert len(muestras) == pytest.approx(3 * 16_000, rel=0.05)
    assert 0 < float(np.abs(muestras).max()) <= 1.0  # el tono se oye y no satura


def test_leer_muestras_de_un_archivo_inexistente_falla_claro(tmp_path: Path) -> None:
    with pytest.raises(ErrorDeAudio, match="No existe"):
        leer_muestras(tmp_path / "no.ogg")
