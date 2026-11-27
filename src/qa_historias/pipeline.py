"""Pipeline fijo: ingesta → preprocesamiento → estructurador → base de datos.

Decisión de arquitectura: **no hay agente orquestador**. El orden de los pasos
está escrito aquí, en código, y no lo decide un modelo. Cada paso es una
función que recibe lo que necesita y ejecuta sus efectos (escribir en disco,
en la base). Los agentes, cuando lleguen, se llaman desde aquí y solo
devuelven datos.

Hoy (fase 1) solo existe el paso de ingesta.

Estado por reunión (RF-03)
--------------------------
Cada reunión tiene ``datos/reuniones/<id>/estado.json`` con la huella
(SHA-256) de cada archivo copiado y cuándo terminó cada paso. Con eso:

- una segunda ingesta compara huellas y, si nada cambió, no escribe nada;
- si alguien borra o altera un archivo en ``datos/``, se detecta y se repone;
- los pasos de las fases siguientes registran su avance en el mismo archivo.
"""

import hashlib
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter

from qa_historias.dominio.modelos import EventoPantalla
from qa_historias.ingesta.base import (
    ARCHIVO_FRAMES,
    ARCHIVO_GRABACIONES,
    ARCHIVO_PARTICIPANTES,
    ARCHIVO_REGISTRO,
    ARCHIVO_TRANSCRIPT,
    ARCHIVO_VIDEO,
    FuenteDeReunion,
    ReunionCruda,
    id_corto,
)
from qa_historias.logs import contexto_reunion

log = logging.getLogger(__name__)

ARCHIVO_ESTADO = "estado.json"
_frames_json = TypeAdapter(list[EventoPantalla])


# --- Estado por reunión ----------------------------------------------------------


class EstadoReunion(BaseModel):
    """Contenido de ``estado.json``: qué se procesó ya de una reunión."""

    reunion_id: str
    # nombre de archivo → huella del contenido copiado
    archivos: dict[str, str] = Field(default_factory=dict)
    # nombre del paso ("ingesta", luego "preprocesamiento", ...) → cuándo terminó
    pasos: dict[str, datetime] = Field(default_factory=dict)


def carpeta_reunion(dir_datos: Path, reunion_id: str) -> Path:
    return dir_datos / "reuniones" / id_corto(reunion_id)


def leer_estado(carpeta: Path, reunion_id: str) -> EstadoReunion:
    ruta = carpeta / ARCHIVO_ESTADO
    if ruta.is_file():
        return EstadoReunion.model_validate_json(ruta.read_text(encoding="utf-8"))
    return EstadoReunion(reunion_id=reunion_id)


def _escribir_atomico(ruta: Path, contenido: bytes) -> None:
    """Escribe en un temporal y lo renombra: nunca queda un archivo a medias."""
    temporal = ruta.with_name(ruta.name + ".tmp")
    temporal.write_bytes(contenido)
    os.replace(temporal, ruta)


def _sha256(contenido: bytes) -> str:
    return hashlib.sha256(contenido).hexdigest()


# --- Paso 1: ingesta (RF-01, RF-03) ------------------------------------------------


class ResultadoIngesta(BaseModel):
    reunion_id: str
    carpeta: Path
    archivos_escritos: list[str]

    @property
    def sin_cambios(self) -> bool:
        return not self.archivos_escritos


def _serializar(reunion: ReunionCruda) -> dict[str, bytes]:
    """Cada respuesta de la API se guarda en su propio archivo, con el mismo nombre
    que en los fixtures. ``by_alias`` conserva el camelCase de Google, así que la
    copia en ``datos/`` tiene la misma forma que la respuesta original."""

    def json_api(modelo: BaseModel) -> bytes:
        return modelo.model_dump_json(by_alias=True, exclude_none=True, indent=2).encode()

    archivos = {
        ARCHIVO_REGISTRO: json_api(reunion.registro),
        ARCHIVO_PARTICIPANTES: json_api(reunion.participantes),
        ARCHIVO_GRABACIONES: json_api(reunion.grabaciones),
        ARCHIVO_TRANSCRIPT: json_api(reunion.entradas_transcript),
    }
    if reunion.frames is not None:
        archivos[ARCHIVO_FRAMES] = _frames_json.dump_json(reunion.frames, indent=2)
    return archivos


def ingerir(fuente: FuenteDeReunion, reunion_id: str, dir_datos: Path) -> ResultadoIngesta:
    """Copia una reunión a ``datos/reuniones/<id>/`` de forma idempotente.

    No sabe si la fuente es simulada o real: solo usa la interfaz.
    """
    corto = id_corto(reunion_id)
    with contexto_reunion(corto):
        log.info("ingesta iniciada")
        reunion = fuente.obtener(reunion_id)

        carpeta = carpeta_reunion(dir_datos, corto)
        carpeta.mkdir(parents=True, exist_ok=True)
        estado = leer_estado(carpeta, corto)
        escritos: list[str] = []

        # JSON: se compara contra lo que hay en disco, no solo contra el estado,
        # para reponer archivos borrados o modificados a mano.
        for nombre, contenido in _serializar(reunion).items():
            huella = _sha256(contenido)
            ruta = carpeta / nombre
            if ruta.is_file() and _sha256(ruta.read_bytes()) == huella:
                estado.archivos[nombre] = huella
                continue
            _escribir_atomico(ruta, contenido)
            estado.archivos[nombre] = huella
            escritos.append(nombre)

        # v1 toma solo la primera grabación de la reunión.
        # Video: puede pesar cientos de MB, así que no se rehashea; se confía en
        # la huella que reporta la fuente y en que el archivo siga ahí.
        for grabacion in reunion.grabaciones.recordings[:1]:
            huella_video = fuente.huella_video(reunion_id, grabacion)
            ruta_video = carpeta / ARCHIVO_VIDEO
            if huella_video is None:
                continue
            if estado.archivos.get(ARCHIVO_VIDEO) == huella_video and ruta_video.is_file():
                continue
            temporal = ruta_video.with_name(ruta_video.name + ".tmp")
            fuente.descargar_video(reunion_id, grabacion, temporal)
            os.replace(temporal, ruta_video)
            estado.archivos[ARCHIVO_VIDEO] = huella_video
            escritos.append(ARCHIVO_VIDEO)

        if escritos:
            estado.pasos["ingesta"] = datetime.now(UTC)
            _escribir_atomico(carpeta / ARCHIVO_ESTADO, estado.model_dump_json(indent=2).encode())
            log.info("ingesta terminada", extra={"archivos_escritos": escritos})
        else:
            log.info("ingesta sin cambios")

        return ResultadoIngesta(reunion_id=corto, carpeta=carpeta, archivos_escritos=escritos)
