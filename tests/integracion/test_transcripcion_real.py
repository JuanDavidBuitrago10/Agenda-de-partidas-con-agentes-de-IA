"""Transcripción real con faster-whisper sobre habla sintética en español.

Usa el modelo de ``QA_MODELO_TRANSCRIPCION`` (se descarga la primera vez) y
espeak-ng para generar la voz, así no hace falta una grabación real (RNF-08).
Corre solo con:

    uv run pytest -m integracion tests/integracion/test_transcripcion_real.py -s
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from qa_historias.config import Configuracion
from qa_historias.dominio.modelos import tiempo_a_segundos
from qa_historias.preprocesamiento.audio import LimitesBloque, preparar_audio
from qa_historias.preprocesamiento.transcripcion import transcribir_bloques
from qa_historias.preprocesamiento.transcripcion_local import TranscriptorLocal

pytestmark = [
    pytest.mark.integracion,
    pytest.mark.skipif(
        not all(shutil.which(h) for h in ("ffmpeg", "ffprobe", "espeak-ng")),
        reason="hacen falta ffmpeg, ffprobe y espeak-ng",
    ),
]

FRASE_1 = "La historia veinte trata del inicio de sesión con correo."
FRASE_2 = "El botón de pagar debe quedar deshabilitado si el carrito está vacío."


def _voz(texto: str, ruta: Path) -> Path:
    subprocess.run(["espeak-ng", "-v", "es", "-s", "140", "-w", str(ruta), texto], check=True)
    return ruta


def _mp4_con_dos_frases(carpeta: Path) -> Path:
    """MP4 con FRASE_1 al inicio, 30 s de silencio y FRASE_2 desde el segundo ~35."""
    v1 = _voz(FRASE_1, carpeta / "v1.wav")
    v2 = _voz(FRASE_2, carpeta / "v2.wav")
    video = carpeta / "reunion.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(v1),
            "-f", "lavfi", "-t", "30", "-i", "anullsrc=r=22050:cl=mono",
            "-i", str(v2),
            "-f", "lavfi", "-i", "color=c=gray:s=160x120:r=5",
            "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]",
            "-map", "3:v", "-map", "[a]", "-shortest",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(video),
        ],
        check=True,
    )  # fmt: skip
    return video


@pytest.fixture(scope="module")
def transcriptor() -> TranscriptorLocal:
    config = Configuracion()
    return TranscriptorLocal(
        config.requerir("modelo_transcripcion"),
        config.idioma_transcripcion,
        config.dispositivo_transcripcion,
    )


def _palabras(texto: str) -> set[str]:
    return {p.strip(".,").lower() for p in texto.split()}


# La voz de espeak-ng es robótica y un modelo pequeño confunde algunas palabras
# ("carrito" → "cabito"). Por eso se exige la mayoría de las palabras clave de
# cada frase, no todas: lo que se prueba aquí es el recorrido (tiempos, bloques,
# solape), no la calidad de Whisper con voces sintéticas.
CLAVES_1 = {"historia", "inicio", "sesión", "correo"}
CLAVES_2 = {"botón", "carrito", "está", "vacío"}


@pytest.mark.parametrize(
    "limites",
    [
        LimitesBloque(max_segundos=600, max_bytes=20 * 1024 * 1024, solape_segundos=10),
        # Fuerza 3 bloques de ~14 s con 6 s de solape sobre un audio de ~42 s.
        LimitesBloque(max_segundos=15, max_bytes=20 * 1024 * 1024, solape_segundos=6),
    ],
    ids=["un-bloque", "en-bloques"],
)
def test_transcribe_las_dos_frases_en_su_minuto(
    tmp_path: Path, transcriptor: TranscriptorLocal, limites: LimitesBloque
) -> None:
    bloques = preparar_audio(_mp4_con_dos_frases(tmp_path), tmp_path, limites)

    eventos = transcribir_bloques(bloques, transcriptor)

    for evento in eventos:
        print(evento.t, evento.texto)
    # La frase 1 suena en 0-4 s; la frase 2, desde el segundo ~33. Entre ellas hay
    # silencio: cada frase debe salir una sola vez (el solape no la repite).
    primera = [e for e in eventos if tiempo_a_segundos(e.t) < 10]
    segunda = [e for e in eventos if 30 <= tiempo_a_segundos(e.t) <= 42]
    assert len(primera) == 1, primera
    assert len(segunda) == 1, segunda
    assert len(eventos) == 2, eventos

    assert len(_palabras(primera[0].texto) & CLAVES_1) >= 3
    assert len(_palabras(segunda[0].texto) & CLAVES_2) >= 3
