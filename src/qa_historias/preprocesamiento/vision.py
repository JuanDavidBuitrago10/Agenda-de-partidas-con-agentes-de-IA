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

from qa_historias.dominio.modelos import EventoPantalla
from qa_historias.preprocesamiento.frames import FrameExtraido


class DescriptorDeFrames(ABC):
    @abstractmethod
    def describir(self, frame: FrameExtraido, carpeta_reunion: Path) -> EventoPantalla:
        """Describe un frame. No escribe nada salvo su propia caché."""
