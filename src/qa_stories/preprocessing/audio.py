"""Audio de una grabación, listo para transcribir (paso previo a la transcripción).

Decisiones:

- **Se transcribe el audio, no el video.** Lo primero es extraer el audio en
  mono a 16 kHz (la frecuencia con la que trabaja Whisper) y comprimido con
  Opus. Una hora de reunión pasa de cientos de MB de video a unos 15 MB de
  audio: eso solo ya aligera la mayor parte de la carga.
- **Bloques si el audio es largo o pesado.** Si pasa del máximo de duración o
  de tamaño, se corta en bloques de igual duración. Cada bloque (salvo el
  último) se extiende unos segundos sobre el siguiente: así una frase partida
  en el corte aparece completa en al menos un bloque. Quitar las frases
  repetidas del solape le toca a la transcripción, no a este módulo.
- **El tamaño se mide sobre el audio extraído**, que es lo que se transcribe.
  Un transcriptor remoto con límite por archivo (unos 25 MB en las APIs de
  Whisper) recibe bloques que ya lo cumplen; el local ni se entera.
- ``planear_bloques`` es una función pura (solo aritmética) para probar las
  reglas de corte sin ffmpeg. Lo que llama a ffmpeg es una capa delgada encima.

Todos los tiempos están en segundos desde el inicio del video, igual que la
línea de tiempo.
"""

import json
import logging
import math
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)

# Formato del audio para transcribir. No son nombres de modelo ni secretos, y
# cambiarlos no cambia el resultado de forma relevante: por eso son constantes.
SAMPLE_RATE_HZ = 16_000
CHANNELS = 1
CODEC = "libopus"
BITRATE = "32k"
EXTENSION = ".ogg"

AUDIO_DIR = "audio"
AUDIO_FILE = f"audio{EXTENSION}"


class AudioError(RuntimeError):
    """ffmpeg o ffprobe no están disponibles o no pudieron procesar el archivo."""


class MediaInfo(BaseModel):
    """Lo que ffprobe dice de un archivo de video o audio."""

    model_config = ConfigDict(frozen=True)

    duration_s: float = Field(gt=0)
    size_bytes: int = Field(ge=0)
    has_audio: bool
    # Fecha de grabación según los metadatos del contenedor, si los trae.
    created: datetime | None = None


class PlannedSpan(BaseModel):
    model_config = ConfigDict(frozen=True)

    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class AudioBlock(PlannedSpan):
    """Un archivo de audio en disco y el tramo del video que cubre."""

    path: Path


class BlockLimits(BaseModel):
    """Cuándo y cómo partir el audio. Sale de la configuración (``QA_*``)."""

    model_config = ConfigDict(frozen=True)

    max_seconds: int = Field(gt=0)
    max_bytes: int = Field(gt=0)
    overlap_seconds: int = Field(ge=0)


def plan_blocks(duration_s: float, size_bytes: int, limits: BlockLimits) -> list[PlannedSpan]:
    """Divide ``[0, duracion_s]`` en tramos que respetan los dos límites.

    El número de bloques es el mayor que exige cada límite; todos duran lo
    mismo, para no dejar un último bloque de pocos segundos. Cada tramo salvo
    el último se alarga ``solape_segundos`` sobre el siguiente.

    Supone que el tamaño crece en proporción a la duración, lo que vale para
    audio con tasa de bits constante como el que se extrae aquí.
    """
    if duration_s <= 0:
        raise ValueError(f"La duración debe ser positiva: {duration_s}")
    if limits.overlap_seconds >= limits.max_seconds:
        raise ValueError("El solape debe ser menor que la duración máxima de un bloque.")

    by_duration = math.ceil(duration_s / limits.max_seconds)
    by_size = math.ceil(size_bytes / limits.max_bytes)
    count = max(1, by_duration, by_size)
    if count == 1:
        return [PlannedSpan(start_s=0, end_s=duration_s)]

    length = duration_s / count
    spans = []
    for i in range(count):
        start = i * length
        end = (
            duration_s
            if i == count - 1
            else min(duration_s, (i + 1) * length + limits.overlap_seconds)
        )
        spans.append(PlannedSpan(start_s=start, end_s=end))
    return spans


# --- ffmpeg / ffprobe ------------------------------------------------------------------


def _run_bytes(command: list[str]) -> bytes:
    if shutil.which(command[0]) is None:
        raise AudioError(f"No se encontró {command[0]}. Instala ffmpeg para procesar videos.")
    try:
        result = subprocess.run(command, capture_output=True, check=True)
    except subprocess.CalledProcessError as error:
        text = (error.stderr or b"").decode("utf-8", errors="replace")
        detail = text.strip().splitlines()[-1:] or ["sin detalle"]
        raise AudioError(f"{command[0]} falló: {detail[0]}") from error
    return result.stdout


def _run(command: list[str]) -> str:
    return _run_bytes(command).decode("utf-8")


def read_samples(path: Path) -> NDArray[np.float32]:
    """Decodifica un audio a muestras ``float32`` mono a 16 kHz, lo que espera Whisper.

    Se decodifica con el mismo ffmpeg del resto del módulo en lugar del
    decodificador interno de faster-whisper (PyAV): así hay una sola herramienta
    de audio y no dependemos de que las versiones de faster-whisper y PyAV sean
    compatibles entre sí (con PyAV 19 no lo son). Un bloque de 10 minutos ocupa
    unos 38 MB en memoria.
    """
    if not path.is_file():
        raise AudioError(f"No existe el archivo {path}")
    raw = _run_bytes(
        [
            "ffmpeg", "-v", "error",
            "-i", str(path),
            "-f", "f32le",
            "-ac", str(CHANNELS),
            "-ar", str(SAMPLE_RATE_HZ),
            "-",
        ]
    )  # fmt: skip
    return np.frombuffer(raw, dtype=np.float32)


def probe(path: Path) -> MediaInfo:
    """Duración, tamaño, si tiene audio y fecha de creación de un archivo."""
    if not path.is_file():
        raise AudioError(f"No existe el archivo {path}")
    output = _run(
        [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )  # fmt: skip
    data = json.loads(output)
    fmt = data.get("format", {})
    try:
        duration = float(fmt["duration"])
    except (KeyError, ValueError) as error:
        raise AudioError(f"ffprobe no informó la duración de {path.name}") from error

    created_txt = fmt.get("tags", {}).get("creation_time")
    created = None
    if created_txt:
        try:
            created = datetime.fromisoformat(created_txt.replace("Z", "+00:00"))
        except ValueError:
            log.warning("creation_time ilegible en los metadatos", extra={"valor": created_txt})

    return MediaInfo(
        duration_s=duration,
        size_bytes=path.stat().st_size,
        has_audio=any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
        created=created,
    )


def _encode(
    source: Path, destination: Path, start_s: float | None, duration_s: float | None
) -> None:
    """Extrae (o recorta) audio en el formato de transcripción.

    Se recodifica en vez de copiar el flujo: así cada corte cae en el segundo
    pedido y no en el paquete de audio más cercano, y el desplazamiento de cada
    bloque es exacto.
    """
    command = ["ffmpeg", "-v", "error", "-y"]
    if start_s is not None:
        command += ["-ss", f"{start_s:.3f}"]
    command += ["-i", str(source)]
    if duration_s is not None:
        command += ["-t", f"{duration_s:.3f}"]
    command += [
        "-vn",
        "-ac", str(CHANNELS),
        "-ar", str(SAMPLE_RATE_HZ),
        "-c:a", CODEC,
        "-b:a", BITRATE,
        str(destination),
    ]  # fmt: skip
    _run(command)


def extract_audio(video: Path, destination: Path) -> MediaInfo:
    """Deja en ``destino`` el audio de ``video`` y devuelve su información."""
    video_info = probe(video)
    if not video_info.has_audio:
        raise AudioError(f"{video.name} no tiene pista de audio: no hay nada que transcribir.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _encode(video, destination, start_s=None, duration_s=None)
    info = probe(destination)
    log.info(
        "audio extraído",
        extra={
            "duracion_s": round(info.duration_s, 1),
            "mb_video": round(video_info.size_bytes / 1e6, 1),
            "mb_audio": round(info.size_bytes / 1e6, 1),
        },
    )
    return info


def prepare_audio(video: Path, meeting_folder: Path, limits: BlockLimits) -> list[AudioBlock]:
    """Extrae el audio del video y, si hace falta, lo parte en bloques.

    Todo queda en ``<carpeta_reunion>/audio/``. Se rehace en cada llamada: los
    bloques de una corrida anterior se borran para no mezclar cortes distintos
    si cambiaron los límites.
    """
    folder = meeting_folder / AUDIO_DIR
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)

    audio = folder / AUDIO_FILE
    info = extract_audio(video, audio)
    spans = plan_blocks(info.duration_s, info.size_bytes, limits)
    if len(spans) == 1:
        return [AudioBlock(path=audio, start_s=0, end_s=info.duration_s)]

    blocks = []
    for i, span in enumerate(spans):
        path = folder / f"bloque_{i:03d}{EXTENSION}"
        _encode(audio, path, start_s=span.start_s, duration_s=span.duration_s)
        blocks.append(AudioBlock(path=path, start_s=span.start_s, end_s=span.end_s))
    log.info("audio dividido en bloques", extra={"bloques": len(blocks)})
    return blocks
