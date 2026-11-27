"""Extracción de frames en cambios de escena (RF-04).

Solo la interfaz por ahora. La implementación con ffmpeg llega en la fase 6:
extraerá un frame cada vez que la pantalla cambie más que un umbral
configurable, así una pantalla quieta no produce frames repetidos.

Por qué una interfaz: el pipeline depende de "algo que extrae frames", no de
ffmpeg. Las pruebas usan un extractor falso, y si mañana se cambia ffmpeg por
otra herramienta, el pipeline no se entera.
"""

from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel

from qa_historias.dominio.modelos import Tiempo


class FrameExtraido(BaseModel):
    t: Tiempo  # desde el inicio de la grabación
    frame: str  # ruta relativa del PNG


class ExtractorDeFrames(ABC):
    @abstractmethod
    def extraer(self, video: Path, carpeta_reunion: Path) -> list[FrameExtraido]:
        """Extrae los frames de ``video`` y los guarda dentro de ``carpeta_reunion``."""
