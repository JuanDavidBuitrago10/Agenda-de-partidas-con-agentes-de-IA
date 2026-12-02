"""Pipeline fijo: ingesta → preprocesamiento → estructurador → base de datos.

Decisión de arquitectura: **no hay agente orquestador**. El orden de los pasos
está escrito aquí, en código, y no lo decide un modelo. Cada paso es una
función que recibe lo que necesita y ejecuta sus efectos (escribir en disco,
en la base). Los agentes, cuando lleguen, se llaman desde aquí y solo
devuelven datos.

Pasos implementados: ingesta (fase 1), preprocesamiento (fase 2),
estructurador (fase 3) y persistencia (fase 4).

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
from zoneinfo import ZoneInfo

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, TypeAdapter

from qa_stories.agents import structurer as agente_estructurador
from qa_stories.agents.client import ConsumoLLM
from qa_stories.domain.models import ScreenEvent, Timeline, VoiceEvent
from qa_stories.domain.validation import ValidationResult, validate_output
from qa_stories.ingestion.base import (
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
    ReunionNoEncontrada,
    dividir_por_grabacion,
    id_corto,
    leer_carpeta_reunion,
)
from qa_stories.logs import contexto_reunion
from qa_stories.persistence import repositories
from qa_stories.persistence.embeddings import GeneradorEmbeddings
from qa_stories.persistence.repositories import Conexion, DatosReunion, ResumenGuardado
from qa_stories.preprocessing.audio import LimitesBloque, preparar_audio
from qa_stories.preprocessing.frames import ExtractorDeFrames
from qa_stories.preprocessing.timeline import construir_linea_de_tiempo
from qa_stories.preprocessing.transcription import Transcriptor, transcribir_bloques
from qa_stories.preprocessing.vision import DescriptorDeFrames

log = logging.getLogger(__name__)

ARCHIVO_ESTADO = "estado.json"
_frames_json = TypeAdapter(list[ScreenEvent])


# --- Estado por reunión ----------------------------------------------------------


class EstadoReunion(BaseModel):
    """Contenido de ``estado.json``: qué se procesó ya de una reunión."""

    meeting_id: str
    # nombre de archivo → huella del contenido copiado
    archivos: dict[str, str] = Field(default_factory=dict)
    # nombre del paso ("ingesta", luego "preprocesamiento", ...) → cuándo terminó
    pasos: dict[str, datetime] = Field(default_factory=dict)


def carpeta_reunion(dir_datos: Path, meeting_id: str) -> Path:
    return dir_datos / "reuniones" / id_corto(meeting_id)


def leer_estado(carpeta: Path, meeting_id: str) -> EstadoReunion:
    ruta = carpeta / ARCHIVO_ESTADO
    if ruta.is_file():
        return EstadoReunion.model_validate_json(ruta.read_text(encoding="utf-8"))
    return EstadoReunion(meeting_id=meeting_id)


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

    meeting_id: str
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
        ARCHIVO_REGISTRO: json_api(reunion.record),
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
                extra={"reunion_omitida": omitida.meeting_id, "motivo": omitida.reason},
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
    with contexto_reunion(reunion.meeting_id):
        carpeta = carpeta_reunion(dir_datos, reunion.meeting_id)
        carpeta.mkdir(parents=True, exist_ok=True)
        estado = leer_estado(carpeta, reunion.meeting_id)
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
            meeting_id=reunion.meeting_id, carpeta=carpeta, archivos_escritos=escritos
        )


# --- Paso 2: preprocesamiento (RF-04 a RF-06) -----------------------------------------

ARCHIVO_LINEA_TIEMPO = "linea_tiempo.json"


class PreprocesamientoNoDisponible(RuntimeError):
    """Hace falta transcribir el video, pero no hay transcriptor configurado."""


class ResultadoPreprocesamiento(BaseModel):
    meeting_id: str
    ruta: Path
    eventos_voz: int
    eventos_pantalla: int
    sin_cambios: bool

    @property
    def events(self) -> int:
        return self.eventos_voz + self.eventos_pantalla


def _eventos_pantalla(
    reunion: ReunionCruda,
    carpeta: Path,
    extractor: ExtractorDeFrames | None,
    descriptor: DescriptorDeFrames | None,
) -> list[ScreenEvent]:
    """Decide de dónde salen las descripciones de pantalla.

    1. Si la reunión ya trae ``frames.json`` (modo simulado), se usan tal cual
       y no se llama a ffmpeg ni a visión (RF-04).
    2. Si hay video, se extraen frames y se describen (fase 6).
    3. Si no hay ni lo uno ni lo otro, la línea de tiempo solo tendrá voz.

    No pregunta el modo: mira qué datos hay.
    """
    if reunion.frames is not None:
        return reunion.frames
    video = carpeta / ARCHIVO_VIDEO
    if not video.is_file():
        log.warning("reunión sin video ni frames: la línea de tiempo solo tendrá voz")
        return []
    if extractor is None or descriptor is None:
        # Antes esto era un error. Desde que la voz puede salir del audio del
        # video, una reunión con solo el MP4 ya tiene una línea de tiempo útil:
        # se arma con la voz y la pantalla llega cuando exista el extractor.
        log.warning(
            "la reunión tiene video pero no frames.json ni extractor de frames: "
            "la línea de tiempo no tendrá eventos de pantalla"
        )
        return []
    return [descriptor.describir(f, carpeta) for f in extractor.extraer(video, carpeta)]


# Voz transcrita del video, guardada para no volver a transcribir (lo caro del
# preprocesamiento) si el video y el modelo no cambiaron.
ARCHIVO_TRANSCRIPCION = "transcripcion.json"


class Transcripcion(BaseModel):
    """Contenido de ``transcripcion.json``."""

    huella_video: str
    modelo: str
    events: list[VoiceEvent]


def _huella_archivo(ruta: Path) -> str:
    """SHA-256 por partes: un video de una hora no se carga entero en memoria."""
    huella = hashlib.sha256()
    with ruta.open("rb") as archivo:
        while parte := archivo.read(1024 * 1024):
            huella.update(parte)
    return huella.hexdigest()


def _eventos_voz(
    meeting_id: str,
    reunion: ReunionCruda,
    carpeta: Path,
    transcriptor: Transcriptor | None,
    limites: LimitesBloque | None,
) -> list[VoiceEvent] | None:
    """Decide de dónde sale la voz. ``None`` significa "del transcript de Meet".

    1. Si la reunión trae transcript de Meet con entradas, se usa ese: tiene
       los nombres de quien habla, que Whisper no conoce.
    2. Si no lo trae pero hay video, se transcribe el audio del video, en
       bloques si es largo o pesado. El resultado queda en
       ``transcripcion.json`` y se reutiliza mientras el video y el modelo
       sean los mismos.
    3. Si no hay ni lo uno ni lo otro, la línea de tiempo no tendrá voz.
    """
    if reunion.entradas_transcript.transcript_entries:
        return None
    video = carpeta / ARCHIVO_VIDEO
    if not video.is_file():
        log.warning("reunión sin transcript ni video: la línea de tiempo no tendrá voz")
        return None
    if transcriptor is None or limites is None:
        raise PreprocesamientoNoDisponible(
            "La reunión no trae transcript de Meet y hay que transcribir el video, pero no "
            "hay transcriptor configurado. Define QA_MODELO_TRANSCRIPCION en el .env "
            "(por ejemplo, small)."
        )

    huella = _huella_archivo(video)
    ruta = carpeta / ARCHIVO_TRANSCRIPCION
    if ruta.is_file():
        guardada = Transcripcion.model_validate_json(ruta.read_bytes())
        if guardada.huella_video == huella and guardada.modelo == transcriptor.modelo:
            log.info("transcripción reutilizada", extra={"eventos": len(guardada.events)})
            return guardada.events

    bloques = preparar_audio(video, carpeta, limites)
    events = transcribir_bloques(bloques, transcriptor)
    contenido = Transcripcion(
        huella_video=huella, modelo=transcriptor.modelo, events=events
    ).model_dump_json(indent=2)
    _escribir_atomico(ruta, contenido.encode())
    estado = leer_estado(carpeta, meeting_id)
    estado.archivos[ARCHIVO_TRANSCRIPCION] = _sha256(contenido.encode())
    estado.pasos["transcripcion"] = datetime.now(UTC)
    _guardar_estado(carpeta, estado)
    return events


def preprocesar(
    meeting_id: str,
    dir_datos: Path,
    zona_horaria: ZoneInfo,
    extractor: ExtractorDeFrames | None = None,
    descriptor: DescriptorDeFrames | None = None,
    transcriptor: Transcriptor | None = None,
    limites: LimitesBloque | None = None,
) -> ResultadoPreprocesamiento:
    """Construye la línea de tiempo de una reunión ya ingerida y la guarda en disco.

    ``transcriptor`` y ``limites`` solo se usan si la reunión no trae
    transcript de Meet y hay que sacar la voz del video (ver ``_eventos_voz``).
    Guardarla en la tabla ``eventos`` (RF-06) le toca a ``registrar_eventos``.
    """
    corto = id_corto(meeting_id)
    with contexto_reunion(corto):
        carpeta = carpeta_reunion(dir_datos, corto)
        try:
            reunion = leer_carpeta_reunion(carpeta)
        except ReunionNoEncontrada as error:
            raise ReunionNoEncontrada(
                f"La reunión {corto!r} no está ingerida en {dir_datos}. Corre primero qa ingest."
            ) from error

        voz = _eventos_voz(corto, reunion, carpeta, transcriptor, limites)
        pantalla = _eventos_pantalla(reunion, carpeta, extractor, descriptor)
        linea = construir_linea_de_tiempo(corto, reunion, pantalla, zona_horaria, voz)

        contenido = linea.model_dump_json(indent=2).encode()
        ruta = carpeta / ARCHIVO_LINEA_TIEMPO
        sin_cambios = ruta.is_file() and ruta.read_bytes() == contenido
        if not sin_cambios:
            _escribir_atomico(ruta, contenido)
            estado = leer_estado(carpeta, corto)
            estado.archivos[ARCHIVO_LINEA_TIEMPO] = _sha256(contenido)
            estado.pasos["preprocesamiento"] = datetime.now(UTC)
            _guardar_estado(carpeta, estado)

        n_voz = sum(1 for e in linea.events if e.type == "voice")
        resultado = ResultadoPreprocesamiento(
            meeting_id=corto,
            ruta=ruta,
            eventos_voz=n_voz,
            eventos_pantalla=len(linea.events) - n_voz,
            sin_cambios=sin_cambios,
        )
        log.info(
            "línea de tiempo lista",
            extra={"eventos": resultado.events, "sin_cambios": sin_cambios},
        )
        return resultado


# --- Paso 3: estructurador (RF-07, RF-08) -----------------------------------------------

ARCHIVO_ESTRUCTURA = "estructura.json"


class ResultadoEstructuracion(BaseModel):
    """Salida del agente ya validada, más lo que costó obtenerla."""

    meeting_id: str
    validacion: ValidationResult
    intentos: int
    consumo: list[ConsumoLLM]


def leer_linea_de_tiempo(dir_datos: Path, meeting_id: str) -> Timeline:
    corto = id_corto(meeting_id)
    ruta = carpeta_reunion(dir_datos, corto) / ARCHIVO_LINEA_TIEMPO
    if not ruta.is_file():
        raise ReunionNoEncontrada(
            f"La reunión {corto!r} no tiene línea de tiempo. Corre primero qa preprocesar."
        )
    return Timeline.model_validate_json(ruta.read_text(encoding="utf-8"))


def estructurar(
    meeting_id: str,
    dir_datos: Path,
    modelo: BaseChatModel,
    max_intentos: int,
    max_reintentos_llm: int = 0,
) -> ResultadoEstructuracion:
    """Llama al agente estructurador, valida su salida y la deja en disco.

    El resultado validado queda en ``datos/reuniones/<id>/estructura.json``;
    **no toca la base**. Guardar en Postgres es el paso 4 (``qa guardar``), que
    lee ese archivo. Separarlos permite revisar lo que propone el agente antes
    de que entre a la base, y reintentar ``qa guardar`` sin volver a pagar el
    modelo. Quien escribe el archivo es este código, no el agente.
    """
    corto = id_corto(meeting_id)
    with contexto_reunion(corto):
        linea = leer_linea_de_tiempo(dir_datos, corto)
        # El agente decide (devuelve JSON) ...
        cruda = agente_estructurador.estructurar(linea, modelo, max_intentos, max_reintentos_llm)
        # ... y el código verifica (RF-08).
        validacion = validate_output(cruda.json_texto, linea)

        for rechazo in validacion.rejected:
            log.warning("registro rechazado", extra={"rechazo": rechazo.model_dump()})
        log.info(
            "estructuración terminada",
            extra={
                "historias": [v.record.story_id for v in validacion.valid],
                "en_revision": validacion.in_review,
                "rechazados": len(validacion.rejected),
                "intentos": cruda.intentos,
                "tokens_entrada": sum(c.tokens_entrada for c in cruda.consumo),
                "tokens_salida": sum(c.tokens_salida for c in cruda.consumo),
            },
        )
        resultado = ResultadoEstructuracion(
            meeting_id=corto,
            validacion=validacion,
            intentos=cruda.intentos,
            consumo=cruda.consumo,
        )
        carpeta = carpeta_reunion(dir_datos, corto)
        contenido = resultado.model_dump_json(indent=2).encode()
        _escribir_atomico(carpeta / ARCHIVO_ESTRUCTURA, contenido)
        estado = leer_estado(carpeta, corto)
        estado.archivos[ARCHIVO_ESTRUCTURA] = _sha256(contenido)
        estado.pasos["estructuracion"] = datetime.now(UTC)
        _guardar_estado(carpeta, estado)
        return resultado


# --- Paso 4: persistencia (RF-06, RF-09) ---------------------------------------------------


def datos_reunion(dir_datos: Path, meeting_id: str, linea: Timeline) -> DatosReunion:
    """Fila de ``reuniones`` a partir de lo ingerido. Rutas relativas a ``datos/``."""
    corto = id_corto(meeting_id)
    carpeta = carpeta_reunion(dir_datos, corto)
    cruda = leer_carpeta_reunion(carpeta)
    relativa = Path("reuniones") / corto
    return DatosReunion(
        id=corto,
        meeting_date=linea.meeting_date,
        participantes=sorted({p.nombre_visible for p in cruda.participantes.participants}),
        ruta_video=(relativa / ARCHIVO_VIDEO).as_posix()
        if (carpeta / ARCHIVO_VIDEO).is_file()
        else None,
        ruta_transcript=(relativa / ARCHIVO_TRANSCRIPT).as_posix(),
    )


def registrar_eventos(meeting_id: str, dir_datos: Path, conexion: Conexion) -> int:
    """RF-06: la línea de tiempo entra a la tabla ``eventos`` antes del agente."""
    corto = id_corto(meeting_id)
    with contexto_reunion(corto):
        linea = leer_linea_de_tiempo(dir_datos, corto)
        repositories.guardar_eventos(conexion, datos_reunion(dir_datos, corto, linea), linea)
        log.info("eventos guardados en la base", extra={"eventos": len(linea.events)})
        return len(linea.events)


def leer_estructura(dir_datos: Path, meeting_id: str) -> ResultadoEstructuracion:
    corto = id_corto(meeting_id)
    ruta = carpeta_reunion(dir_datos, corto) / ARCHIVO_ESTRUCTURA
    if not ruta.is_file():
        raise ReunionNoEncontrada(
            f"La reunión {corto!r} no tiene estructura. Corre primero qa estructurar."
        )
    return ResultadoEstructuracion.model_validate_json(ruta.read_text(encoding="utf-8"))


def guardar(
    meeting_id: str,
    dir_datos: Path,
    conexion: Conexion,
    embeddings: GeneradorEmbeddings,
) -> ResumenGuardado:
    """Persiste registros, eventos y fragmentos con embeddings (RF-09).

    Lee ``linea_tiempo.json`` y ``estructura.json``: no llama a ningún agente.
    Reprocesar reemplaza todo lo de la reunión en una sola transacción.
    """
    corto = id_corto(meeting_id)
    with contexto_reunion(corto):
        linea = leer_linea_de_tiempo(dir_datos, corto)
        estructura = leer_estructura(dir_datos, corto)
        validacion = estructura.validacion

        fragmentos = repositories.armar_fragmentos(linea, validacion.valid, validacion.unassigned)
        vectores = embeddings.generar([f.text for f in fragmentos])
        summary = repositories.guardar_reunion(
            conexion,
            datos_reunion(dir_datos, corto, linea),
            linea,
            validacion.valid,
            fragmentos,
            vectores,
            embeddings.modelo,
        )

        carpeta = carpeta_reunion(dir_datos, corto)
        estado = leer_estado(carpeta, corto)
        estado.pasos["persistencia"] = datetime.now(UTC)
        _guardar_estado(carpeta, estado)
        log.info("reunión guardada en la base", extra={"resumen": summary.model_dump()})
        return summary
