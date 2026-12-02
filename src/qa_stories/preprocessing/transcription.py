"""Transcripción del audio de un MP4 a eventos de voz (alternativa al transcript de Meet).

La especificación (sección 10, riesgos) prevé transcribir el audio del MP4 con
Whisper "como alternativa detrás de la misma interfaz". Este módulo es esa
interfaz y la lógica que no depende del motor:

- ``Transcriptor`` transcribe **un** archivo de audio y devuelve segmentos con
  tiempos relativos a ese archivo. Hoy hay una implementación local
  (``transcripcion_local.py``); una remota (API) se agrega sin tocar nada más.
- ``unir_bloques`` pasa los segmentos de cada bloque a tiempos del video
  completo y resuelve el solape entre bloques.
- ``transcribir_bloques`` hace las dos cosas y devuelve ``EventoVoz``, el mismo
  contrato que sale del transcript de Meet. El resto del pipeline no distingue
  de dónde vino la voz.

Cómo se resuelve el solape
--------------------------
Dos bloques vecinos comparten unos segundos de audio, así que lo dicho ahí sale
dos veces, y el borde de cada bloque suele traer una frase cortada. Se fija un
**punto de corte en la mitad del solape**: del bloque anterior se toma lo que
empieza antes del corte y del siguiente, lo que empieza después. Así cada
palabra se toma del bloque donde tiene más contexto a ambos lados (la mitad
del solape como mínimo), que es donde Whisper la transcribe mejor.

Si un segmento cruza el corte y trae tiempos por palabra, se parte por palabras
(nada se pierde ni se repite). Si no los trae, se decide por su inicio.
"""

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from qa_stories.domain.models import VoiceEvent, seconds_to_time
from qa_stories.preprocessing.audio import AudioBlock
from qa_stories.preprocessing.timeline import UNKNOWN_SPEAKER

log = logging.getLogger(__name__)


class Word(BaseModel):
    model_config = ConfigDict(frozen=True)

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    text: str


class TranscribedSegment(BaseModel):
    """Una frase transcrita. Los tiempos son relativos al archivo transcrito
    hasta que ``unir_bloques`` los pasa a tiempos del video."""

    model_config = ConfigDict(frozen=True)

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    text: str
    words: list[Word] = []


class Transcriber(ABC):
    """Transcribe un archivo de audio. No escribe nada (salvo su propia caché de modelo)."""

    @property
    @abstractmethod
    def modelo(self) -> str:
        """Nombre del modelo usado, para los logs."""

    @abstractmethod
    def transcribe(self, audio: Path) -> list[TranscribedSegment]:
        """Segmentos de ``audio`` en orden, con tiempos relativos a ese archivo."""


# --- Unión de bloques (lógica pura) ------------------------------------------------------


def _shift(segment: TranscribedSegment, offset: float) -> TranscribedSegment:
    return TranscribedSegment(
        start_s=segment.start_s + offset,
        end_s=segment.end_s + offset,
        text=segment.text,
        words=[
            Word(
                start_s=p.start_s + offset,
                end_s=p.end_s + offset,
                text=p.text,
            )
            for p in segment.words
        ],
    )


def _from_words(words: list[Word]) -> TranscribedSegment:
    # Whisper entrega cada palabra con su espacio inicial (" hola"): unir sin
    # separador y quitar los bordes conserva la puntuación tal como vino.
    return TranscribedSegment(
        start_s=words[0].start_s,
        end_s=words[-1].end_s,
        text="".join(p.text for p in words).strip(),
        words=words,
    )


def _trim(
    segments: list[TranscribedSegment], from_s: float | None, to_s: float | None
) -> list[TranscribedSegment]:
    """Lo que empieza en ``[desde, hasta)``. Un segmento que cruza un límite se
    parte por palabras si las trae; si no, cuenta su inicio."""

    def inside(t: float) -> bool:
        return (from_s is None or t >= from_s) and (to_s is None or t < to_s)

    result = []
    for segment in segments:
        if segment.words:
            words = [p for p in segment.words if inside(p.start_s)]
            if words:
                result.append(segment if len(words) == len(segment.words) else _from_words(words))
        elif inside(segment.start_s):
            result.append(segment)
    return result


def merge_blocks(
    transcribed: list[tuple[AudioBlock, list[TranscribedSegment]]],
) -> list[TranscribedSegment]:
    """Pasa los segmentos de cada bloque a tiempos del video y resuelve el solape.

    ``transcritos`` viene en el orden de los bloques. El punto de corte entre un
    bloque y el siguiente es la mitad de la zona que comparten.
    """
    cuts = [
        (current.end_s + next_block.start_s) / 2
        for (current, _), (next_block, _) in zip(transcribed, transcribed[1:], strict=False)
    ]
    merged: list[TranscribedSegment] = []
    for i, (block, segments) in enumerate(transcribed):
        absolute = [_shift(s, block.start_s) for s in segments]
        from_s = cuts[i - 1] if i > 0 else None
        to_s = cuts[i] if i < len(cuts) else None
        merged.extend(_trim(absolute, from_s, to_s))
    return merged


def to_voice_events(segments: list[TranscribedSegment]) -> list[VoiceEvent]:
    """``EventoVoz`` por segmento con texto. Whisper no identifica a quien habla.

    El segundo se trunca (09:05.9 → 09:05), con la misma regla que el
    transcript de Meet en ``linea_tiempo.py``.
    """
    return [
        VoiceEvent(
            t=seconds_to_time(int(s.start_s)),
            speaker=UNKNOWN_SPEAKER,
            text=s.text.strip(),
        )
        for s in sorted(segments, key=lambda s: s.start_s)
        if s.text.strip()
    ]


def transcribe_blocks(blocks: list[AudioBlock], transcriptor: Transcriber) -> list[VoiceEvent]:
    """Transcribe cada bloque y devuelve la voz de todo el video, en orden."""
    transcribed = []
    for i, block in enumerate(blocks, start=1):
        start = time.monotonic()
        segments = transcriptor.transcribe(block.path)
        log.info(
            "bloque transcrito",
            extra={
                "bloque": f"{i}/{len(blocks)}",
                "modelo": transcriptor.modelo,
                "segmentos": len(segments),
                "audio_s": round(block.duration_s, 1),
                "tardo_s": round(time.monotonic() - start, 1),
            },
        )
        transcribed.append((block, segments))
    return to_voice_events(merge_blocks(transcribed))
