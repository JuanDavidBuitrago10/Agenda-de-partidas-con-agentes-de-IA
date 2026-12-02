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

from qa_stories.preprocessing.audio import (
    AUDIO_DIR,
    AudioError,
    BlockLimits,
    PlannedSpan,
    extract_audio,
    plan_blocks,
    prepare_audio,
    probe,
    read_samples,
)

MB = 1024 * 1024
HOLGADO = BlockLimits(max_seconds=600, max_bytes=20 * MB, overlap_seconds=3)


# --- planear_bloques (sin ffmpeg) -----------------------------------------------------


def test_audio_corto_y_liviano_queda_en_un_solo_bloque() -> None:
    assert plan_blocks(300, 2 * MB, HOLGADO) == [PlannedSpan(start_s=0, end_s=300)]


def test_audio_largo_se_divide_por_duracion() -> None:
    spans = plan_blocks(1800, 5 * MB, HOLGADO)  # 30 min, liviano

    assert len(spans) == 3
    assert [t.start_s for t in spans] == [0, 600, 1200]
    assert [t.end_s for t in spans] == [603, 1203, 1800]


def test_audio_pesado_se_divide_por_tamano_aunque_sea_corto() -> None:
    spans = plan_blocks(400, 50 * MB, HOLGADO)  # 50 MB / 20 MB → 3 bloques

    assert len(spans) == 3


def test_gana_el_limite_que_exige_mas_bloques() -> None:
    # Por duración pide 2 (1200/600); por tamaño, 4 (70/20).
    assert len(plan_blocks(1200, 70 * MB, HOLGADO)) == 4


def test_bloques_cubren_todo_el_audio_sin_huecos() -> None:
    spans = plan_blocks(3725.4, 10 * MB, HOLGADO)

    assert spans[0].start_s == 0
    assert spans[-1].end_s == 3725.4
    for current, next_block in zip(spans, spans[1:], strict=False):
        assert current.end_s > next_block.start_s  # se solapan: no hay huecos


def test_el_ultimo_bloque_no_lleva_solape_ni_pasa_del_final() -> None:
    spans = plan_blocks(1200, MB, HOLGADO)

    assert spans[-1].end_s == 1200
    assert all(t.end_s <= 1200 for t in spans)


def test_bloques_de_igual_duracion_salvo_el_solape() -> None:
    spans = plan_blocks(1500, MB, HOLGADO)  # 3 bloques de 500 s

    assert [round(t.duration_s) for t in spans] == [503, 503, 500]


def test_solape_mayor_que_el_bloque_es_un_error() -> None:
    with pytest.raises(ValueError, match="solape"):
        plan_blocks(100, MB, BlockLimits(max_seconds=5, max_bytes=MB, overlap_seconds=5))


def test_duracion_no_positiva_es_un_error() -> None:
    with pytest.raises(ValueError, match="positiva"):
        plan_blocks(0, MB, HOLGADO)


# --- Con ffmpeg ---------------------------------------------------------------------------

requiere_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe no instalados",
)


def _mp4(path: Path, seconds: int, con_audio: bool = True) -> Path:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=blue:s=160x120:d={seconds}",
    ]
    if con_audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if con_audio:
        command += ["-c:a", "aac", "-shortest"]
    command += ["-metadata", "creation_time=2026-11-26T15:00:00Z", str(path)]
    subprocess.run(command, check=True)
    return path


@requiere_ffmpeg
def test_inspeccionar_lee_duracion_audio_y_fecha_de_creacion(tmp_path: Path) -> None:
    info = probe(_mp4(tmp_path / "v.mp4", 4))

    assert info.duration_s == pytest.approx(4, abs=0.2)
    assert info.has_audio
    assert info.created is not None and info.created.isoformat() == "2026-11-26T15:00:00+00:00"


@requiere_ffmpeg
def test_extraer_audio_deja_un_archivo_mas_liviano_con_la_misma_duracion(tmp_path: Path) -> None:
    video = _mp4(tmp_path / "v.mp4", 6)

    info = extract_audio(video, tmp_path / "a.ogg")

    assert (tmp_path / "a.ogg").is_file()
    assert info.duration_s == pytest.approx(6, abs=0.2)
    assert not info.created or info.duration_s > 0
    assert info.size_bytes < video.stat().st_size


@requiere_ffmpeg
def test_video_sin_audio_se_rechaza_con_un_mensaje_claro(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="no tiene pista de audio"):
        extract_audio(_mp4(tmp_path / "mudo.mp4", 2, con_audio=False), tmp_path / "a.ogg")


@requiere_ffmpeg
def test_archivo_inexistente_se_rechaza(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="No existe"):
        probe(tmp_path / "no-esta.mp4")


@requiere_ffmpeg
def test_preparar_audio_corto_devuelve_un_bloque(tmp_path: Path) -> None:
    blocks = prepare_audio(_mp4(tmp_path / "v.mp4", 5), tmp_path, HOLGADO)

    assert len(blocks) == 1
    assert blocks[0].start_s == 0
    assert blocks[0].path.parent == tmp_path / AUDIO_DIR


@requiere_ffmpeg
def test_preparar_audio_largo_corta_bloques_con_su_desplazamiento(tmp_path: Path) -> None:
    limits = BlockLimits(max_seconds=4, max_bytes=20 * MB, overlap_seconds=1)

    blocks = prepare_audio(_mp4(tmp_path / "v.mp4", 10), tmp_path, limits)

    assert len(blocks) == 3
    # El AAC del MP4 sintético agrega unos milisegundos a los 10 s.
    assert [b.start_s for b in blocks] == pytest.approx([0, 10 / 3, 20 / 3], abs=0.05)
    for block in blocks:
        duracion_real = probe(block.path).duration_s
        assert duracion_real == pytest.approx(block.duration_s, abs=0.15)


@requiere_ffmpeg
def test_preparar_audio_otra_vez_no_deja_bloques_viejos(tmp_path: Path) -> None:
    video = _mp4(tmp_path / "v.mp4", 10)
    prepare_audio(video, tmp_path, BlockLimits(max_seconds=2, max_bytes=20 * MB, overlap_seconds=0))

    prepare_audio(video, tmp_path, HOLGADO)

    assert sorted(p.name for p in (tmp_path / AUDIO_DIR).iterdir()) == ["audio.ogg"]


@requiere_ffmpeg
def test_leer_muestras_devuelve_float32_mono_a_16_khz(tmp_path: Path) -> None:
    audio = tmp_path / "a.ogg"
    extract_audio(_mp4(tmp_path / "v.mp4", 3), audio)

    muestras = read_samples(audio)

    assert muestras.dtype == np.float32
    assert len(muestras) == pytest.approx(3 * 16_000, rel=0.05)
    assert 0 < float(np.abs(muestras).max()) <= 1.0  # el tono se oye y no satura


def test_leer_muestras_de_un_archivo_inexistente_falla_claro(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="No existe"):
        read_samples(tmp_path / "no.ogg")
