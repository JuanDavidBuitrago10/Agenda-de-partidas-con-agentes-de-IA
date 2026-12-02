"""Ingesta: obtiene grabación, transcript y metadatos de una reunión.

Es la única capa que sabe que existe Google. Expone la interfaz
``FuenteDeReunion`` (base.py) con dos implementaciones: simulada (fixtures) y
Meet (API real, fase 6), más ``web-videos``
(MP4 subidos al servicio de videos del equipo). ``crear_fuente`` es el único punto que elige entre
ellas; el resto del pipeline recibe la fuente ya construida.
"""

from qa_historias.config import Configuracion, Modo
from qa_historias.ingesta.base import FuenteDeReunion


class ModoNoDisponible(RuntimeError):
    """El modo pedido todavía no está implementado."""


def crear_fuente(modo: Modo, config: Configuracion) -> FuenteDeReunion:
    if modo == "simulado":
        # Import local: cada modo solo carga sus dependencias (el real traerá
        # las librerías de Google, que el modo simulado no necesita).
        from qa_historias.ingesta.simulada import FuenteSimulada

        return FuenteSimulada(config.dir_fixtures)
    if modo == "web-videos":
        from qa_historias.ingesta.web_videos import FuenteWebVideos

        return FuenteWebVideos(
            config.requerir("web_videos_url"),
            config.requerir("web_videos_api_key"),
            config.dir_datos / "web-videos",
        )
    raise ModoNoDisponible("El modo real (Meet REST API) se implementa en la fase 6.")
