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
FRECUENCIA_HZ = 16_000
CANALES = 1
CODEC = "libopus"
TASA_BITS = "32k"
EXTENSION = ".ogg"

CARPETA_AUDIO = "audio"
ARCHIVO_AUDIO = f"audio{EXTENSION}"


class ErrorDeAudio(RuntimeError):
    """ffmpeg o ffprobe no están disponibles o no pudieron procesar el archivo."""


class InfoMedio(BaseModel):
    """Lo que ffprobe dice de un archivo de video o audio."""

    model_config = ConfigDict(frozen=True)

    duracion_s: float = Field(gt=0)
    tamano_bytes: int = Field(ge=0)
    tiene_audio: bool
    # Fecha de grabación según los metadatos del contenedor, si los trae.
    creado: datetime | None = None


class TramoPlaneado(BaseModel):
    model_config = ConfigDict(frozen=True)

    inicio_s: float = Field(ge=0)
    fin_s: float = Field(gt=0)

    @property
    def duracion_s(self) -> float:
        return self.fin_s - self.inicio_s


class BloqueAudio(TramoPlaneado):
    """Un archivo de audio en disco y el tramo del video que cubre."""

    ruta: Path


class LimitesBloque(BaseModel):
    """Cuándo y cómo partir el audio. Sale de la configuración (``QA_*``)."""

    model_config = ConfigDict(frozen=True)

    max_segundos: int = Field(gt=0)
    max_bytes: int = Field(gt=0)
    solape_segundos: int = Field(ge=0)


def planear_bloques(
    duracion_s: float, tamano_bytes: int, limites: LimitesBloque
) -> list[TramoPlaneado]:
    """Divide ``[0, duracion_s]`` en tramos que respetan los dos límites.

    El número de bloques es el mayor que exige cada límite; todos duran lo
    mismo, para no dejar un último bloque de pocos segundos. Cada tramo salvo
    el último se alarga ``solape_segundos`` sobre el siguiente.

    Supone que el tamaño crece en proporción a la duración, lo que vale para
    audio con tasa de bits constante como el que se extrae aquí.
    """
    if duracion_s <= 0:
        raise ValueError(f"La duración debe ser positiva: {duracion_s}")
    if limites.solape_segundos >= limites.max_segundos:
        raise ValueError("El solape debe ser menor que la duración máxima de un bloque.")

    por_duracion = math.ceil(duracion_s / limites.max_segundos)
    por_tamano = math.ceil(tamano_bytes / limites.max_bytes)
    cantidad = max(1, por_duracion, por_tamano)
    if cantidad == 1:
        return [TramoPlaneado(inicio_s=0, fin_s=duracion_s)]

    largo = duracion_s / cantidad
    tramos = []
    for i in range(cantidad):
        inicio = i * largo
        fin = (
            duracion_s
            if i == cantidad - 1
            else min(duracion_s, (i + 1) * largo + limites.solape_segundos)
        )
        tramos.append(TramoPlaneado(inicio_s=inicio, fin_s=fin))
    return tramos


# --- ffmpeg / ffprobe ------------------------------------------------------------------


def _ejecutar_bytes(comando: list[str]) -> bytes:
    if shutil.which(comando[0]) is None:
        raise ErrorDeAudio(f"No se encontró {comando[0]}. Instala ffmpeg para procesar videos.")
    try:
        resultado = subprocess.run(comando, capture_output=True, check=True)
    except subprocess.CalledProcessError as error:
        texto = (error.stderr or b"").decode("utf-8", errors="replace")
        detalle = texto.strip().splitlines()[-1:] or ["sin detalle"]
        raise ErrorDeAudio(f"{comando[0]} falló: {detalle[0]}") from error
    return resultado.stdout


def _ejecutar(comando: list[str]) -> str:
    return _ejecutar_bytes(comando).decode("utf-8")


def leer_muestras(ruta: Path) -> NDArray[np.float32]:
    """Decodifica un audio a muestras ``float32`` mono a 16 kHz, lo que espera Whisper.

    Se decodifica con el mismo ffmpeg del resto del módulo en lugar del
    decodificador interno de faster-whisper (PyAV): así hay una sola herramienta
    de audio y no dependemos de que las versiones de faster-whisper y PyAV sean
    compatibles entre sí (con PyAV 19 no lo son). Un bloque de 10 minutos ocupa
    unos 38 MB en memoria.
    """
    if not ruta.is_file():
        raise ErrorDeAudio(f"No existe el archivo {ruta}")
    crudo = _ejecutar_bytes(
        [
            "ffmpeg", "-v", "error",
            "-i", str(ruta),
            "-f", "f32le",
            "-ac", str(CANALES),
            "-ar", str(FRECUENCIA_HZ),
            "-",
        ]
    )  # fmt: skip
    return np.frombuffer(crudo, dtype=np.float32)


def inspeccionar(ruta: Path) -> InfoMedio:
    """Duración, tamaño, si tiene audio y fecha de creación de un archivo."""
    if not ruta.is_file():
        raise ErrorDeAudio(f"No existe el archivo {ruta}")
    salida = _ejecutar(
        [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(ruta),
        ]
    )  # fmt: skip
    datos = json.loads(salida)
    formato = datos.get("format", {})
    try:
        duracion = float(formato["duration"])
    except (KeyError, ValueError) as error:
        raise ErrorDeAudio(f"ffprobe no informó la duración de {ruta.name}") from error

    creado_txt = formato.get("tags", {}).get("creation_time")
    creado = None
    if creado_txt:
        try:
            creado = datetime.fromisoformat(creado_txt.replace("Z", "+00:00"))
        except ValueError:
            log.warning("creation_time ilegible en los metadatos", extra={"valor": creado_txt})

    return InfoMedio(
        duracion_s=duracion,
        tamano_bytes=ruta.stat().st_size,
        tiene_audio=any(s.get("codec_type") == "audio" for s in datos.get("streams", [])),
        creado=creado,
    )


def _codificar(
    origen: Path, destino: Path, inicio_s: float | None, duracion_s: float | None
) -> None:
    """Extrae (o recorta) audio en el formato de transcripción.

    Se recodifica en vez de copiar el flujo: así cada corte cae en el segundo
    pedido y no en el paquete de audio más cercano, y el desplazamiento de cada
    bloque es exacto.
    """
    comando = ["ffmpeg", "-v", "error", "-y"]
    if inicio_s is not None:
        comando += ["-ss", f"{inicio_s:.3f}"]
    comando += ["-i", str(origen)]
    if duracion_s is not None:
        comando += ["-t", f"{duracion_s:.3f}"]
    comando += [
        "-vn",
        "-ac", str(CANALES),
        "-ar", str(FRECUENCIA_HZ),
        "-c:a", CODEC,
        "-b:a", TASA_BITS,
        str(destino),
    ]  # fmt: skip
    _ejecutar(comando)


def extraer_audio(video: Path, destino: Path) -> InfoMedio:
    """Deja en ``destino`` el audio de ``video`` y devuelve su información."""
    info_video = inspeccionar(video)
    if not info_video.tiene_audio:
        raise ErrorDeAudio(f"{video.name} no tiene pista de audio: no hay nada que transcribir.")
    destino.parent.mkdir(parents=True, exist_ok=True)
    _codificar(video, destino, inicio_s=None, duracion_s=None)
    info = inspeccionar(destino)
    log.info(
        "audio extraído",
        extra={
            "duracion_s": round(info.duracion_s, 1),
            "mb_video": round(info_video.tamano_bytes / 1e6, 1),
            "mb_audio": round(info.tamano_bytes / 1e6, 1),
        },
    )
    return info


def preparar_audio(video: Path, carpeta_reunion: Path, limites: LimitesBloque) -> list[BloqueAudio]:
    """Extrae el audio del video y, si hace falta, lo parte en bloques.

    Todo queda en ``<carpeta_reunion>/audio/``. Se rehace en cada llamada: los
    bloques de una corrida anterior se borran para no mezclar cortes distintos
    si cambiaron los límites.
    """
    carpeta = carpeta_reunion / CARPETA_AUDIO
    if carpeta.exists():
        shutil.rmtree(carpeta)
    carpeta.mkdir(parents=True)

    audio = carpeta / ARCHIVO_AUDIO
    info = extraer_audio(video, audio)
    tramos = planear_bloques(info.duracion_s, info.tamano_bytes, limites)
    if len(tramos) == 1:
        return [BloqueAudio(ruta=audio, inicio_s=0, fin_s=info.duracion_s)]

    bloques = []
    for i, tramo in enumerate(tramos):
        ruta = carpeta / f"bloque_{i:03d}{EXTENSION}"
        _codificar(audio, ruta, inicio_s=tramo.inicio_s, duracion_s=tramo.duracion_s)
        bloques.append(BloqueAudio(ruta=ruta, inicio_s=tramo.inicio_s, fin_s=tramo.fin_s))
    log.info("audio dividido en bloques", extra={"bloques": len(bloques)})
    return bloques
