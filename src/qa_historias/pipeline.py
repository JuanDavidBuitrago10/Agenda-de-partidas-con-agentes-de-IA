"""Pipeline fijo: ingesta → preprocesamiento → estructurador → base de datos.

Decisión de arquitectura: **no hay agente orquestador**. El orden de los pasos
está escrito aquí, en código, y no lo decide un modelo. Cada paso es una
función que recibe lo que necesita y ejecuta sus efectos (escribir en disco,
en la base). Los agentes, cuando lleguen, se llaman desde aquí y solo
devuelven datos.

Pasos implementados: ingesta (fase 1) y preprocesamiento (fase 2).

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
    GrabacionOmitida,
    ReunionCruda,
    ReunionDeGrabacion,
    dividir_por_grabacion,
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


def _guardar_estado(carpeta: Path, estado: EstadoReunion) -> None:
    _escribir_atomico(carpeta / ARCHIVO_ESTADO, estado.model_dump_json(indent=2).encode())


def _sha256(contenido: bytes) -> str:
    return hashlib.sha256(contenido).hexdigest()


# --- Paso 1: ingesta (RF-01, RF-03) ------------------------------------------------


class ResultadoIngesta(BaseModel):
    """Resultado para una reunión (una grabación)."""

    reunion_id: str
    carpeta: Path
    archivos_escritos: list[str]

    @property
    def sin_cambios(self) -> bool:
        return not self.archivos_escritos


class ResultadoIngestaLlamada(BaseModel):
    """Resultado de ingerir una llamada: una entrada por grabación lista."""

    id_llamada: str
    reuniones: list[ResultadoIngesta]
    omitidas: list[GrabacionOmitida]
    entradas_fuera_de_grabacion: int

    @property
    def sin_cambios(self) -> bool:
        return all(r.sin_cambios for r in self.reuniones)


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


def ingerir(fuente: FuenteDeReunion, id_llamada: str, dir_datos: Path) -> ResultadoIngestaLlamada:
    """Ingiere una llamada: una carpeta ``datos/reuniones/<id>/`` por grabación.

    No sabe si la fuente es simulada o real: solo usa la interfaz.
    """
    corto = id_corto(id_llamada)
    with contexto_reunion(corto):
        log.info("ingesta de la llamada iniciada")
        division = dividir_por_grabacion(corto, fuente.obtener(id_llamada))
        for omitida in division.omitidas:
            log.warning(
                "grabación omitida",
                extra={"reunion_omitida": omitida.reunion_id, "motivo": omitida.motivo},
            )
        if division.entradas_fuera_de_grabacion:
            log.warning(
                "entradas del transcript fuera de toda grabación",
                extra={"cantidad": division.entradas_fuera_de_grabacion},
            )

    resultados = [
        _ingerir_grabacion(fuente, id_llamada, reunion, dir_datos) for reunion in division.reuniones
    ]
    return ResultadoIngestaLlamada(
        id_llamada=corto,
        reuniones=resultados,
        omitidas=division.omitidas,
        entradas_fuera_de_grabacion=division.entradas_fuera_de_grabacion,
    )


def _ingerir_grabacion(
    fuente: FuenteDeReunion, id_llamada: str, reunion: ReunionDeGrabacion, dir_datos: Path
) -> ResultadoIngesta:
    """Copia una reunión (una grabación) a su carpeta de forma idempotente."""
    with contexto_reunion(reunion.reunion_id):
        carpeta = carpeta_reunion(dir_datos, reunion.reunion_id)
        carpeta.mkdir(parents=True, exist_ok=True)
        estado = leer_estado(carpeta, reunion.reunion_id)
        escritos: list[str] = []

        # JSON: se compara contra lo que hay en disco, no solo contra el estado,
        # para reponer archivos borrados o modificados a mano.
        for nombre, contenido in _serializar(reunion.datos).items():
            huella = _sha256(contenido)
            ruta = carpeta / nombre
            if ruta.is_file() and _sha256(ruta.read_bytes()) == huella:
                estado.archivos[nombre] = huella
                continue
            _escribir_atomico(ruta, contenido)
            estado.archivos[nombre] = huella
            escritos.append(nombre)

        # Video: puede pesar cientos de MB, así que no se rehashea; se confía en
        # la huella que reporta la fuente y en que el archivo siga ahí.
        huella_video = fuente.huella_video(id_llamada, reunion.grabacion)
        ruta_video = carpeta / ARCHIVO_VIDEO
        if huella_video is not None and not (
            estado.archivos.get(ARCHIVO_VIDEO) == huella_video and ruta_video.is_file()
        ):
            temporal = ruta_video.with_name(ruta_video.name + ".tmp")
            fuente.descargar_video(id_llamada, reunion.grabacion, temporal)
            os.replace(temporal, ruta_video)
            estado.archivos[ARCHIVO_VIDEO] = huella_video
            escritos.append(ARCHIVO_VIDEO)

        if escritos:
            estado.pasos["ingesta"] = datetime.now(UTC)
            _guardar_estado(carpeta, estado)
            log.info("ingesta terminada", extra={"archivos_escritos": escritos})
        else:
            log.info("ingesta sin cambios")

        return ResultadoIngesta(
            reunion_id=reunion.reunion_id, carpeta=carpeta, archivos_escritos=escritos
        )
