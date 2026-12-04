"""Descripción de frames con un modelo de visión (RF-05).

Solo la interfaz por ahora. La implementación llega en la fase 6: enviará cada
frame a un modelo multimodal (configurado por variable de entorno, RNF-03),
validará su JSON y guardará la descripción en caché por hash del frame, para
que reprocesar no vuelva a llamar al modelo.

La salida es directamente un ``EventoPantalla`` (``t``, ``frame``,
``descripcion``, ``ids_visibles``): el mismo contrato que ``frames.json`` en
modo simulado. Así el resto del pipeline no distingue de dónde vino.
"""

from abc import ABC, abstractmethod
from pathlib import Path

from qa_stories.domain.models import ScreenEvent
from qa_stories.preprocessing.frames import ExtractedFrame


class FrameDescriber(ABC):
    @property
    def name(self) -> str:
        """Identifies how screens were read, so a change of reader reads them again."""
        return "ocr"

    @abstractmethod
    def describe(self, frame: ExtractedFrame, meeting_folder: Path) -> ScreenEvent:
        """Describe un frame. No escribe nada salvo su propia caché."""

    def describe_many(
        self, frames: list[ExtractedFrame], meeting_folder: Path
    ) -> list[ScreenEvent]:
        """All frames, in the same order. A remote reader overrides it to go in parallel."""
        return [self.describe(f, meeting_folder) for f in frames]

    def finish(self, events: list[ScreenEvent]) -> list[ScreenEvent]:
        """Clean-up across all screens of the meeting, once they are described."""
        return events
