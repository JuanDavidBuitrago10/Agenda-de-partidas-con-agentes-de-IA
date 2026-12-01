"""Repositorios: guardar una reunión procesada y buscar fragmentos (RF-09).

Dos partes:

1. ``armar_fragmentos`` es **pura**: decide qué textos se indexan para la
   búsqueda semántica. Se prueba sin base de datos.
2. ``guardar_reunion``, ``guardar_eventos`` y ``buscar`` hablan con Postgres.

Reprocesar una reunión **reemplaza** sus registros, eventos y fragmentos en una
sola transacción (RF-09): primero se borra lo anterior de esa reunión y luego se
inserta lo nuevo. Si algo falla a la mitad, no queda nada a medias.

Qué es un fragmento
-------------------
- ``voz``: una frase, asignada a la historia en cuyo segmento cae.
- ``pantalla``: la descripción de una pantalla, asignada igual.
- ``registro``: piezas del registro de cada historia (resumen, cada
  comportamiento, caso de prueba, caso borde y pregunta abierta), y cada tramo
  sin asignar con su motivo (``historia_id`` nulo). Se parten en piezas cortas
  porque el modelo de embeddings recorta textos largos (unos 128 tokens).
"""

import uuid
from datetime import date, datetime, timedelta
from typing import Any, Literal

import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from qa_historias.dominio.modelos import (
    EventoPantalla,
    EventoVoz,
    LineaDeTiempo,
    RegistroDeHistoria,
    Tiempo,
    TramoSinAsignar,
    segundos_a_tiempo,
    tiempo_a_segundos,
)
from qa_historias.dominio.validacion import RegistroValidado

Conexion = psycopg.Connection[tuple[Any, ...]]
TipoFragmento = Literal["voz", "pantalla", "registro"]


class DatosReunion(BaseModel):
    """Fila de la tabla ``reuniones``."""

    id: str
    fecha: date
    participantes: list[str]
    ruta_video: str | None = None
    ruta_transcript: str | None = None


class Fragmento(BaseModel):
    tipo: TipoFragmento
    historia_id: str | None
    minuto_inicio: Tiempo | None
    minuto_fin: Tiempo | None
    texto: str


class FragmentoEncontrado(Fragmento):
    reunion_id: str
    fecha: date
    distancia: float  # coseno: 0 = idéntico, 2 = opuesto


class ResumenGuardado(BaseModel):
    reunion_id: str
    registros: int
    en_revision: int
    eventos: int
    fragmentos: int


# --- Fragmentos (puro) ----------------------------------------------------------------


def _historia_en(t: str, segmentos: list[tuple[int, int, str]]) -> str | None:
    """Historia cuyo segmento ``[inicio, fin)`` contiene ``t``.

    Si dos segmentos se solapan gana el que empezó más tarde: es el tema al que
    la conversación acaba de pasar.
    """
    segundo = tiempo_a_segundos(t)
    candidatas = [(inicio, hid) for inicio, fin, hid in segmentos if inicio <= segundo < fin]
    return max(candidatas)[1] if candidatas else None


def armar_fragmentos(
    linea: LineaDeTiempo,
    registros: list[RegistroValidado],
    sin_asignar: list[TramoSinAsignar],
) -> list[Fragmento]:
    segmentos = [
        (tiempo_a_segundos(s.inicio), tiempo_a_segundos(s.fin), v.registro.historia_id)
        for v in registros
        for s in v.registro.segmentos
    ]
    fragmentos: list[Fragmento] = []

    voces = [e for e in linea.eventos if isinstance(e, EventoVoz)]
    pantallas = [e for e in linea.eventos if isinstance(e, EventoPantalla)]
    for i, voz in enumerate(voces):
        fragmentos.append(
            Fragmento(
                tipo="voz",
                historia_id=_historia_en(voz.t, segmentos),
                minuto_inicio=voz.t,
                minuto_fin=voces[i + 1].t if i + 1 < len(voces) else voz.t,
                texto=f"{voz.hablante}: {voz.texto}",
            )
        )
    for i, pantalla in enumerate(pantallas):
        fragmentos.append(
            Fragmento(
                tipo="pantalla",
                historia_id=_historia_en(pantalla.t, segmentos),
                minuto_inicio=pantalla.t,
                minuto_fin=pantallas[i + 1].t if i + 1 < len(pantallas) else None,
                texto=f"Pantalla: {pantalla.descripcion}",
            )
        )

    for validado in registros:
        fragmentos += _fragmentos_de_registro(validado.registro)

    for tramo in sin_asignar:
        fragmentos.append(
            Fragmento(
                tipo="registro",
                historia_id=None,
                minuto_inicio=tramo.inicio,
                minuto_fin=tramo.fin,
                texto=(
                    f"Tramo sin asignar a ninguna historia ({tramo.inicio} a {tramo.fin}), "
                    f"pendiente de revisar: {tramo.motivo}"
                ),
            )
        )
    return fragmentos


def _fragmentos_de_registro(r: RegistroDeHistoria) -> list[Fragmento]:
    """Parte un registro en piezas cortas, cada una con el ID y el título de la historia."""
    inicio = min(r.segmentos, key=lambda s: tiempo_a_segundos(s.inicio)).inicio
    fin = max(r.segmentos, key=lambda s: tiempo_a_segundos(s.fin)).fin

    def pieza(texto: str, desde: str = inicio, hasta: str = fin) -> Fragmento:
        return Fragmento(
            tipo="registro",
            historia_id=r.historia_id,
            minuto_inicio=desde,
            minuto_fin=hasta,
            texto=f"{r.historia_id} {r.titulo}. {texto}",
        )

    fragmentos = [pieza(f"Resumen: {r.resumen}")]
    fragmentos += [pieza(f"Comportamiento esperado: {c}") for c in r.comportamiento_esperado]
    fragmentos += [
        pieza(f"Caso de prueba: {c.descripcion}", c.minuto, c.minuto) for c in r.casos_de_prueba
    ]
    fragmentos += [pieza(f"Caso borde: {c}") for c in r.casos_borde]
    fragmentos += [pieza(f"Pregunta abierta: {p}") for p in r.preguntas_abiertas]
    return fragmentos


# --- Postgres ----------------------------------------------------------------------------


def _intervalo(t: str | None) -> timedelta | None:
    return None if t is None else timedelta(seconds=tiempo_a_segundos(t))


def _tiempo(intervalo: timedelta | None) -> str | None:
    return None if intervalo is None else segundos_a_tiempo(int(intervalo.total_seconds()))


def _guardar_fila_reunion(conexion: Conexion, reunion: DatosReunion) -> None:
    conexion.execute(
        """
        INSERT INTO reuniones (id, fecha, participantes, ruta_video, ruta_transcript, procesada_en)
        VALUES (%s, %s, %s, %s, %s, now())
        ON CONFLICT (id) DO UPDATE SET
            fecha = EXCLUDED.fecha,
            participantes = EXCLUDED.participantes,
            ruta_video = EXCLUDED.ruta_video,
            ruta_transcript = EXCLUDED.ruta_transcript,
            procesada_en = EXCLUDED.procesada_en
        """,
        (
            reunion.id,
            reunion.fecha,
            reunion.participantes,
            reunion.ruta_video,
            reunion.ruta_transcript,
        ),
    )


def _reemplazar_eventos(conexion: Conexion, reunion_id: str, linea: LineaDeTiempo) -> None:
    conexion.execute("DELETE FROM eventos WHERE reunion_id = %s", (reunion_id,))
    with conexion.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO eventos (reunion_id, t, tipo, datos) VALUES (%s, %s, %s, %s)",
            [
                (reunion_id, _intervalo(e.t), e.tipo, Jsonb(e.model_dump(mode="json")))
                for e in linea.eventos
            ],
        )


def guardar_eventos(conexion: Conexion, reunion: DatosReunion, linea: LineaDeTiempo) -> None:
    """RF-06: guarda la línea de tiempo en ``eventos`` antes de llamar al agente."""
    with conexion.transaction():
        _guardar_fila_reunion(conexion, reunion)
        _reemplazar_eventos(conexion, reunion.id, linea)


def guardar_reunion(
    conexion: Conexion,
    reunion: DatosReunion,
    linea: LineaDeTiempo,
    registros: list[RegistroValidado],
    fragmentos: list[Fragmento],
    vectores: list[list[float]],
    modelo_embedding: str,
) -> ResumenGuardado:
    """Reemplaza todo lo de una reunión en **una sola transacción** (RF-09)."""
    if len(vectores) != len(fragmentos):
        raise ValueError("Debe haber un vector por fragmento")

    with conexion.transaction():
        _guardar_fila_reunion(conexion, reunion)
        conexion.execute("DELETE FROM registros_historia WHERE reunion_id = %s", (reunion.id,))
        conexion.execute("DELETE FROM fragmentos WHERE reunion_id = %s", (reunion.id,))
        _reemplazar_eventos(conexion, reunion.id, linea)

        with conexion.cursor() as cursor:
            # La historia es una entidad que vive entre reuniones: se crea la primera
            # vez y su título se actualiza con el de la reunión más reciente procesada.
            cursor.executemany(
                """
                INSERT INTO historias (id, titulo) VALUES (%s, %s)
                ON CONFLICT (id) DO UPDATE SET titulo = EXCLUDED.titulo
                """,
                [(v.registro.historia_id, v.registro.titulo) for v in registros],
            )
            cursor.executemany(
                """
                INSERT INTO registros_historia (historia_id, reunion_id, datos, revision)
                VALUES (%s, %s, %s, %s)
                """,
                [
                    (
                        v.registro.historia_id,
                        reunion.id,
                        Jsonb(v.registro.model_dump(mode="json")),
                        v.revision,
                    )
                    for v in registros
                ],
            )
            cursor.executemany(
                """
                INSERT INTO fragmentos (id, reunion_id, historia_id, tipo, minuto_inicio,
                                        minuto_fin, texto, embedding, modelo_embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)
                """,
                [
                    (
                        uuid.uuid4(),
                        reunion.id,
                        f.historia_id,
                        f.tipo,
                        _intervalo(f.minuto_inicio),
                        _intervalo(f.minuto_fin),
                        f.texto,
                        str(vector),
                        modelo_embedding,
                    )
                    for f, vector in zip(fragmentos, vectores, strict=True)
                ],
            )

    return ResumenGuardado(
        reunion_id=reunion.id,
        registros=len(registros),
        en_revision=sum(1 for v in registros if v.revision),
        eventos=len(linea.eventos),
        fragmentos=len(fragmentos),
    )


def buscar(
    conexion: Conexion,
    vector: list[float],
    modelo_embedding: str,
    limite: int = 8,
    historia_id: str | None = None,
    reunion_id: str | None = None,
    tipo: TipoFragmento | None = None,
) -> list[FragmentoEncontrado]:
    """Búsqueda semántica por distancia coseno, con filtros opcionales.

    Solo compara contra fragmentos del mismo ``modelo_embedding``: vectores de
    modelos distintos no son comparables entre sí.
    """
    condiciones = ["f.modelo_embedding = %(modelo)s"]
    parametros: dict[str, Any] = {
        "vector": str(vector),
        "modelo": modelo_embedding,
        "limite": limite,
    }
    if historia_id is not None:
        condiciones.append("f.historia_id = %(historia_id)s")
        parametros["historia_id"] = historia_id
    if reunion_id is not None:
        condiciones.append("f.reunion_id = %(reunion_id)s")
        parametros["reunion_id"] = reunion_id
    if tipo is not None:
        condiciones.append("f.tipo = %(tipo)s")
        parametros["tipo"] = tipo

    consulta = f"""
        SELECT f.tipo, f.historia_id, f.minuto_inicio, f.minuto_fin, f.texto,
               f.reunion_id, r.fecha, f.embedding <=> %(vector)s::vector AS distancia
        FROM fragmentos f JOIN reuniones r ON r.id = f.reunion_id
        WHERE {" AND ".join(condiciones)}
        ORDER BY distancia
        LIMIT %(limite)s
    """  # las condiciones son texto fijo; los valores van como parámetros
    filas = conexion.execute(consulta, parametros).fetchall()
    return [
        FragmentoEncontrado(
            tipo=fila[0],
            historia_id=fila[1],
            minuto_inicio=_tiempo(fila[2]),
            minuto_fin=_tiempo(fila[3]),
            texto=fila[4],
            reunion_id=fila[5],
            fecha=fila[6],
            distancia=float(fila[7]),
        )
        for fila in filas
    ]


# --- Lecturas para el agente de QA y la API (fase 5) --------------------------------------
# Todas son SELECT. El agente las usa a través de herramientas_qa.py, que además
# las corre dentro de una transacción READ ONLY.


class ResumenHistoria(BaseModel):
    id: str
    titulo: str
    reuniones: list[str]
    en_revision: bool  # alguno de sus registros está marcado para revisión


class RegistroEnReunion(BaseModel):
    reunion_id: str
    fecha: date
    revision: bool
    registro: RegistroDeHistoria


class Captura(BaseModel):
    reunion_id: str
    fecha: date
    t: Tiempo | None
    frame: str
    descripcion: str | None


class ResumenReunion(BaseModel):
    id: str
    fecha: date
    participantes: list[str]
    procesada_en: datetime | None
    historias: list[str]
    tiene_video: bool


def listar_historias(conexion: Conexion) -> list[ResumenHistoria]:
    filas = conexion.execute(
        """
        SELECT h.id, h.titulo,
               array_agg(r.reunion_id ORDER BY m.fecha, r.reunion_id),
               bool_or(r.revision)
        FROM historias h
        JOIN registros_historia r ON r.historia_id = h.id
        JOIN reuniones m ON m.id = r.reunion_id
        GROUP BY h.id, h.titulo
        ORDER BY (substring(h.id FROM 4))::int
        """
    ).fetchall()
    return [ResumenHistoria(id=f[0], titulo=f[1], reuniones=f[2], en_revision=f[3]) for f in filas]


def obtener_registros(conexion: Conexion, historia_id: str) -> list[RegistroEnReunion]:
    """Historial de una historia: un registro por reunión, de la más antigua a la más reciente."""
    filas = conexion.execute(
        """
        SELECT r.reunion_id, m.fecha, r.revision, r.datos
        FROM registros_historia r JOIN reuniones m ON m.id = r.reunion_id
        WHERE r.historia_id = %s
        ORDER BY m.fecha, r.reunion_id
        """,
        (historia_id,),
    ).fetchall()
    return [
        RegistroEnReunion(
            reunion_id=f[0],
            fecha=f[1],
            revision=f[2],
            registro=RegistroDeHistoria.model_validate(f[3]),
        )
        for f in filas
    ]


def obtener_capturas(conexion: Conexion, historia_id: str) -> list[Captura]:
    """Capturas clave de una historia, con su minuto y descripción tomados de ``eventos``."""
    filas = conexion.execute(
        """
        SELECT r.reunion_id, m.fecha, captura.frame, e.t, e.datos ->> 'descripcion'
        FROM registros_historia r
        JOIN reuniones m ON m.id = r.reunion_id
        CROSS JOIN LATERAL jsonb_array_elements_text(r.datos -> 'capturas_clave') AS captura(frame)
        LEFT JOIN eventos e
               ON e.reunion_id = r.reunion_id AND e.tipo = 'pantalla'
              AND e.datos ->> 'frame' = captura.frame
        WHERE r.historia_id = %s
        ORDER BY m.fecha, r.reunion_id, e.t
        """,
        (historia_id,),
    ).fetchall()
    return [
        Captura(reunion_id=f[0], fecha=f[1], frame=f[2], t=_tiempo(f[3]), descripcion=f[4])
        for f in filas
    ]


def listar_reuniones(conexion: Conexion) -> list[ResumenReunion]:
    filas = conexion.execute(
        """
        SELECT m.id, m.fecha, m.participantes, m.procesada_en,
               coalesce(array_agg(r.historia_id ORDER BY r.historia_id)
                        FILTER (WHERE r.historia_id IS NOT NULL), '{}'),
               m.ruta_video IS NOT NULL
        FROM reuniones m LEFT JOIN registros_historia r ON r.reunion_id = m.id
        GROUP BY m.id
        ORDER BY m.fecha DESC, m.id
        """
    ).fetchall()
    return [
        ResumenReunion(
            id=f[0],
            fecha=f[1],
            participantes=f[2],
            procesada_en=f[3],
            historias=f[4],
            tiene_video=f[5],
        )
        for f in filas
    ]


class MarcasDelEntorno(BaseModel):
    """Lo que el pipeline dejó en la base y que el agente de QA lee para orientarse.

    Es la coordinación por estigmergia: el estructurador y el agente de QA no se
    hablan; el primero deja marcas (registros, revisiones, tramos sin historia,
    fragmentos con su modelo de embeddings) y el segundo las percibe.
    """

    reuniones: list[ResumenReunion]
    historias: list[ResumenHistoria]
    tramos_sin_historia: int
    modelos_embedding: list[str]


def marcas_del_entorno(conexion: Conexion) -> MarcasDelEntorno:
    fila = conexion.execute(
        """
        SELECT count(*) FILTER (WHERE historia_id IS NULL),
               coalesce(array_agg(DISTINCT modelo_embedding), '{}')
        FROM fragmentos
        """
    ).fetchone()
    sin_historia, modelos = (0, []) if fila is None else (fila[0], fila[1])
    return MarcasDelEntorno(
        reuniones=listar_reuniones(conexion),
        historias=listar_historias(conexion),
        tramos_sin_historia=sin_historia,
        modelos_embedding=[m for m in modelos if m],
    )


def ruta_video(conexion: Conexion, reunion_id: str) -> str | None:
    fila = conexion.execute(
        "SELECT ruta_video FROM reuniones WHERE id = %s", (reunion_id,)
    ).fetchone()
    return None if fila is None else fila[0]


# --- Conversaciones de QA (las escribe la API, nunca el agente) ------------------------------


class HerramientaUsada(BaseModel):
    """Registro de una llamada a herramienta, guardado junto a la respuesta (RF-10)."""

    nombre: str
    argumentos: dict[str, Any]
    resultados: int | None = None  # cuántos elementos devolvió
    error: str | None = None


class MensajeConversacion(BaseModel):
    rol: Literal["usuario", "asistente"]
    texto: str
    herramientas: list[HerramientaUsada] = []
    en: datetime


class Conversacion(BaseModel):
    id: uuid.UUID
    creada_en: datetime
    mensajes: list[MensajeConversacion]


class ResumenConversacion(BaseModel):
    """Una conversación en la lista para retomarla. ``titulo`` es su primera pregunta."""

    id: uuid.UUID
    creada_en: datetime
    actualizada_en: datetime
    titulo: str
    mensajes: int


def listar_conversaciones(conexion: Conexion, limite: int = 50) -> list[ResumenConversacion]:
    """Las conversaciones con mensajes, de la más reciente a la más antigua.

    Las vacías (creadas pero sin respuesta guardada) no se listan: no hay nada
    que retomar.
    """
    filas = conexion.execute(
        """
        SELECT id, creada_en,
               coalesce((mensajes -> -1 ->> 'en')::timestamptz, creada_en) AS actualizada_en,
               mensajes -> 0 ->> 'texto',
               jsonb_array_length(mensajes)
        FROM conversaciones_qa
        WHERE jsonb_array_length(mensajes) > 0
        ORDER BY actualizada_en DESC, id
        LIMIT %s
        """,
        (limite,),
    ).fetchall()
    return [
        ResumenConversacion(
            id=f[0], creada_en=f[1], actualizada_en=f[2], titulo=f[3] or "", mensajes=f[4]
        )
        for f in filas
    ]


def crear_conversacion(conexion: Conexion) -> uuid.UUID:
    identificador = uuid.uuid4()
    with conexion.transaction():
        conexion.execute(
            "INSERT INTO conversaciones_qa (id, mensajes) VALUES (%s, '[]'::jsonb)",
            (identificador,),
        )
    return identificador


def obtener_conversacion(conexion: Conexion, identificador: uuid.UUID) -> Conversacion | None:
    fila = conexion.execute(
        "SELECT id, creada_en, mensajes FROM conversaciones_qa WHERE id = %s", (identificador,)
    ).fetchone()
    if fila is None:
        return None
    return Conversacion(id=fila[0], creada_en=fila[1], mensajes=fila[2])


def agregar_mensajes(
    conexion: Conexion, identificador: uuid.UUID, mensajes: list[MensajeConversacion]
) -> None:
    nuevos = [m.model_dump(mode="json") for m in mensajes]
    with conexion.transaction():
        cursor = conexion.execute(
            "UPDATE conversaciones_qa SET mensajes = mensajes || %s WHERE id = %s",
            (Jsonb(nuevos), identificador),
        )
        if cursor.rowcount != 1:
            raise LookupError(f"No existe la conversación {identificador}")
