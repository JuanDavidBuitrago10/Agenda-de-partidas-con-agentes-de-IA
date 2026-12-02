"""Ingesta: obtiene grabación, transcript y metadatos de una reunión.

Es la única capa que sabe que existe Google. Expone la interfaz
``FuenteDeReunion`` (base.py) con dos implementaciones: simulada (fixtures) y
Meet (API real, fase 6), más ``web-videos``
(MP4 subidos al servicio de videos del equipo). ``crear_fuente`` es el único punto que elige entre
ellas; el resto del pipeline recibe la fuente ya construida.
"""

from qa_stories.config import Mode, Settings
from qa_stories.ingestion.base import MeetingSource


class ModeUnavailable(RuntimeError):
    """El modo pedido todavía no está implementado."""


def create_source(mode: Mode, config: Settings) -> MeetingSource:
    if mode == "simulado":
        # Import local: cada modo solo carga sus dependencias (el real traerá
        # las librerías de Google, que el modo simulado no necesita).
        from qa_stories.ingestion.simulated import SimulatedSource

        return SimulatedSource(config.fixtures_dir)
    if mode == "web-videos":
        from qa_stories.ingestion.web_videos import WebVideosSource

        return WebVideosSource(
            config.require("web_videos_url"),
            config.require("web_videos_api_key"),
            config.data_dir / "web-videos",
        )
    raise ModeUnavailable("El modo real (Meet REST API) se implementa en la fase 6.")
