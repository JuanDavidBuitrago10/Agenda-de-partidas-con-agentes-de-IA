"""Transcriptor local con faster-whisper (Whisper en CTranslate2).

Por qué local: el audio de las reuniones no sale de la empresa y no tiene
costo por minuto. El día que convenga la API, se agrega otro ``Transcriptor``
y se cambia ``QA_TRANSCRIPTOR``; la extracción de audio, los bloques y la
unión no cambian.

Decisiones:

- El modelo (``QA_MODELO_TRANSCRIPCION``: ``small``, ``medium``, ``large-v3``...)
  se carga una sola vez, la primera vez que se transcribe, y se reutiliza para
  todos los bloques. La primera carga lo descarga de Hugging Face a la caché
  del usuario; no entra al repositorio.
- ``int8`` en CPU: usa menos memoria y es varias veces más rápido que
  ``float32`` con una pérdida de calidad pequeña. En GPU se usa ``float16``.
- ``vad_filter``: salta los silencios antes de transcribir. Ahorra tiempo y
  evita que Whisper "invente" texto en silencios largos, un error conocido.
- ``word_timestamps``: los tiempos por palabra permiten partir una frase en el
  corte entre bloques sin perder ni repetir texto (``unir_bloques``).
- El idioma se fija (``QA_IDIOMA_TRANSCRIPCION``, ``es``) en lugar de
  detectarlo: las reuniones son en español y un bloque que empieza con una
  palabra en inglés no debe cambiar el idioma de todo el bloque.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from qa_stories.preprocessing.audio import read_samples
from qa_stories.preprocessing.transcription import (
    TranscribedSegment,
    Transcriber,
    Word,
)

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

Device = Literal["cpu", "cuda", "auto"]


class _WhisperWord(Protocol):
    start: float
    end: float
    word: str


class _WhisperSegment(Protocol):
    start: float
    end: float
    text: str
    words: list[_WhisperWord] | None


def to_segments(segments: Iterable[_WhisperSegment]) -> list[TranscribedSegment]:
    """Convierte los segmentos de faster-whisper al contrato del proyecto.

    Separada de la clase para probar la conversión sin cargar un modelo.
    Whisper a veces entrega tiempos levemente negativos o con el fin antes del
    inicio en silencios: se acotan a 0 y al inicio, en vez de rechazar el bloque.
    """
    result = []
    for s in segments:
        start = max(0.0, s.start)
        result.append(
            TranscribedSegment(
                start_s=start,
                end_s=max(start, s.end),
                text=s.text.strip(),
                words=[
                    Word(
                        start_s=max(0.0, p.start),
                        end_s=max(0.0, p.start, p.end),
                        text=p.word,
                    )
                    for p in (s.words or [])
                ],
            )
        )
    return result


class LocalTranscriber(Transcriber):
    def __init__(self, modelo: str, language: str, device: Device = "cpu") -> None:
        self._model_name = modelo
        self._language = language
        self._device = device
        # Import diferido: cargar faster-whisper (CTranslate2, ONNX) tarda y
        # ocupa memoria; los comandos que no transcriben no deben pagarlo.
        self._whisper: WhisperModel | None = None

    @property
    def modelo(self) -> str:
        return self._model_name

    def _load(self) -> "WhisperModel":
        if self._whisper is None:
            from faster_whisper import WhisperModel

            compute_type = "float16" if self._device == "cuda" else "int8"
            self._whisper = WhisperModel(
                self._model_name, device=self._device, compute_type=compute_type
            )
        return self._whisper

    def transcribe(self, audio: Path) -> list[TranscribedSegment]:
        segments, _info = self._load().transcribe(
            read_samples(audio),
            language=self._language,
            vad_filter=True,
            word_timestamps=True,
        )
        # ``transcribe`` devuelve un generador perezoso: el trabajo real ocurre
        # al recorrerlo, dentro de a_segmentos.
        return to_segments(segments)
