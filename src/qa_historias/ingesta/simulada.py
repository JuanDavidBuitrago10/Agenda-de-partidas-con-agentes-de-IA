"""Fuente simulada: lee una llamada desde ``fixtures/reuniones/<id>/`` (RF-01).

Los fixtures tienen la forma exacta de las respuestas de la Meet REST API, así
que se validan con los mismos modelos que usará ``FuenteMeet``. Si un fixture
no valida, falla aquí: un fixture inválido simularía una API que no existe.

Limitación del modo simulado: el MP4 opcional (``video.mp4``) y ``frames.json``
corresponden a la primera grabación de la llamada.
"""

import hashlib
import shutil
from pathlib import Path

from qa_historias.ingesta.base import (
    ARCHIVO_VIDEO,
    FuenteDeReunion,
    ReunionCruda,
    ReunionNoEncontrada,
    id_corto,
    leer_carpeta_reunion,
    ordenar_grabaciones,
)
from qa_historias.ingesta.modelos_meet import Recording


class FuenteSimulada(FuenteDeReunion):
    def __init__(self, dir_fixtures: Path) -> None:
        self._dir_fixtures = dir_fixtures

    def obtener(self, id_llamada: str) -> ReunionCruda:
        carpeta = self._dir_fixtures / id_corto(id_llamada)
        try:
            return leer_carpeta_reunion(carpeta)
        except ReunionNoEncontrada as error:
            raise ReunionNoEncontrada(
                f"No hay fixtures para la reunión {id_llamada!r} en {self._dir_fixtures}"
            ) from error

    def _ruta_video(self, id_llamada: str, grabacion: Recording) -> Path | None:
        grabaciones = ordenar_grabaciones(self.obtener(id_llamada).grabaciones.recordings)
        if not grabaciones or grabaciones[0].name != grabacion.name:
            return None
        ruta = self._dir_fixtures / id_corto(id_llamada) / ARCHIVO_VIDEO
        return ruta if ruta.is_file() else None

    def huella_video(self, id_llamada: str, grabacion: Recording) -> str | None:
        ruta = self._ruta_video(id_llamada, grabacion)
        if ruta is None:
            return None
        return hashlib.sha256(ruta.read_bytes()).hexdigest()

    def descargar_video(self, id_llamada: str, grabacion: Recording, destino: Path) -> None:
        ruta = self._ruta_video(id_llamada, grabacion)
        if ruta is None:
            raise ReunionNoEncontrada(
                f"La grabación {grabacion.name!r} no tiene video en los fixtures"
            )
        shutil.copyfile(ruta, destino)
