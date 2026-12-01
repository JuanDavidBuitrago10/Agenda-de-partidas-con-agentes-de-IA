"""Herramientas del agente de QA (RF-10). **Todas son de solo lectura.**

Son ``@tool`` de LangChain cuyos argumentos son modelos Pydantic v2
(``args_schema``): el esquema que ve el modelo y la validación de lo que manda
salen de la misma clase. Si los argumentos son inválidos o la herramienta no
existe, el nodo de herramientas le devuelve el error **al modelo** (para que
corrija) en lugar de romper la conversación.

Solo lectura, en dos capas:

1. Ninguna herramienta llama a funciones de escritura de ``repositorios``.
2. Cada ejecución corre dentro de una transacción ``READ ONLY`` de Postgres: si
   por error una consulta intentara escribir, la base la rechazaría.

Cada herramienta responde ``(contenido, artefacto)``: el contenido (JSON) es
para el modelo; el artefacto (``HerramientaUsada``) es para los eventos y para
guardar junto a la respuesta. Así el registro no depende de volver a parsear lo
que vio el modelo.

La conexión llega como **fábrica** (``FabricaConexion``): la API y la CLI
prestan la conexión de la petición con ``conexion_compartida``; ``langgraph dev``
abre una por llamada.

Por qué ``conexion_compartida`` lleva un candado: cuando el modelo pide varias
herramientas a la vez, el nodo de herramientas de LangGraph las ejecuta **en
paralelo, en hilos**. Una conexión de psycopg no admite dos ``transaction()``
intercalados: el segundo queda anidado como *savepoint* del primero y, si
terminan en otro orden, psycopg lanza ``OutOfOrderTransactionNesting``. El
candado deja pasar una transacción a la vez; lo lento (los embeddings de
``buscar``) se calcula fuera de él y sigue en paralelo.
"""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from qa_historias.dominio.modelos import PATRON_HISTORIA_ID
from qa_historias.persistencia import repositorios
from qa_historias.persistencia.embeddings import GeneradorEmbeddings
from qa_historias.persistencia.repositorios import Conexion, HerramientaUsada, MarcasDelEntorno

FabricaConexion = Callable[[], AbstractContextManager[Conexion]]


def conexion_compartida(conexion: Conexion) -> FabricaConexion:
    """Fábrica que presta siempre ``conexion`` (sin cerrarla), a un usuario a la vez."""
    candado = threading.Lock()

    @contextmanager
    def prestar() -> Iterator[Conexion]:
        with candado:
            yield conexion

    return prestar


# --- Argumentos (Pydantic v2) -------------------------------------------------------------


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArgsListarHistorias(_Args):
    pass


class ArgsHistoria(_Args):
    historia_id: str = Field(pattern=PATRON_HISTORIA_ID, description="ID como HU-20")


class ArgsBuscar(_Args):
    texto: str = Field(min_length=1, description="Qué buscar, en lenguaje natural")
    historia_id: str | None = Field(
        default=None, pattern=PATRON_HISTORIA_ID, description="Limitar a una historia"
    )
    reunion_id: str | None = Field(default=None, description="Limitar a una reunión")
    tipo: Literal["voz", "pantalla", "registro"] | None = Field(
        default=None,
        description="voz: lo dicho; pantalla: lo mostrado; registro: resumen y casos por historia",
    )
    limite: int = Field(default=8, ge=1, le=20)


NOMBRES_HERRAMIENTAS = ("listar_historias", "obtener_historia", "buscar", "ver_capturas")

Resultado = tuple[str, HerramientaUsada]


# --- Ejecución de solo lectura -------------------------------------------------------------


def en_solo_lectura[T](fabrica: FabricaConexion, consulta: Callable[[Conexion], T]) -> T:
    """Corre ``consulta`` dentro de una transacción ``READ ONLY``."""
    with fabrica() as conexion, conexion.transaction():
        conexion.execute("SET TRANSACTION READ ONLY")
        return consulta(conexion)


def _resultado(nombre: str, argumentos: _Args, datos: Any) -> Resultado:
    cantidad = len(datos) if isinstance(datos, list) else None
    if isinstance(datos, dict) and "registros" in datos:
        cantidad = len(datos["registros"])
    return (
        json.dumps(datos, ensure_ascii=False, default=str),
        HerramientaUsada(
            nombre=nombre,
            argumentos=argumentos.model_dump(exclude_none=True),
            resultados=cantidad,
        ),
    )


def leer_marcas(fabrica: FabricaConexion) -> MarcasDelEntorno:
    """Marcas que dejó el pipeline (estigmergia), leídas en solo lectura."""
    return en_solo_lectura(fabrica, repositorios.marcas_del_entorno)


# --- Herramientas ----------------------------------------------------------------------------


def crear_herramientas(fabrica: FabricaConexion, embeddings: GeneradorEmbeddings) -> list[BaseTool]:
    """Las cuatro herramientas, ligadas a una fuente de conexiones y a los embeddings."""

    @tool(
        "listar_historias",
        args_schema=ArgsListarHistorias,
        response_format="content_and_artifact",
    )
    def listar_historias() -> Resultado:
        """Lista todas las historias de usuario registradas, con las reuniones donde se
        discutieron y si alguna está marcada para revisión."""
        datos = en_solo_lectura(
            fabrica,
            lambda c: [h.model_dump(mode="json") for h in repositorios.listar_historias(c)],
        )
        return _resultado("listar_historias", ArgsListarHistorias(), datos)

    @tool("obtener_historia", args_schema=ArgsHistoria, response_format="content_and_artifact")
    def obtener_historia(historia_id: str) -> Resultado:
        """Devuelve el registro completo de una historia en cada reunión: segmentos, resumen,
        comportamiento esperado, casos de prueba con su minuto, casos borde, preguntas
        abiertas, confianza y si está marcado para revisión."""
        args = ArgsHistoria(historia_id=historia_id)
        registros = en_solo_lectura(
            fabrica, lambda c: repositorios.obtener_registros(c, args.historia_id)
        )
        datos: dict[str, Any] = {
            "historia_id": args.historia_id,
            "registros": [r.model_dump(mode="json") for r in registros],
        }
        if not registros:
            datos["nota"] = "Esa historia no está en las reuniones registradas."
        return _resultado("obtener_historia", args, datos)

    @tool("buscar", args_schema=ArgsBuscar, response_format="content_and_artifact")
    def buscar(
        texto: str,
        historia_id: str | None = None,
        reunion_id: str | None = None,
        tipo: Literal["voz", "pantalla", "registro"] | None = None,
        limite: int = 8,
    ) -> Resultado:
        """Búsqueda semántica en lo dicho y mostrado en las reuniones (y en los tramos que no
        se asignaron a ninguna historia). Devuelve fragmentos con reunión, fecha, minuto e
        historia (null si no se asignó a ninguna)."""
        args = ArgsBuscar(
            texto=texto, historia_id=historia_id, reunion_id=reunion_id, tipo=tipo, limite=limite
        )
        # El vector se calcula fuera de la transacción: es una llamada de red.
        vector = embeddings.generar_consulta(args.texto)
        encontrados = en_solo_lectura(
            fabrica,
            lambda c: repositorios.buscar(
                c,
                vector,
                embeddings.modelo,
                limite=args.limite,
                historia_id=args.historia_id,
                reunion_id=args.reunion_id,
                tipo=args.tipo,
            ),
        )
        return _resultado("buscar", args, [f.model_dump(mode="json") for f in encontrados])

    @tool("ver_capturas", args_schema=ArgsHistoria, response_format="content_and_artifact")
    def ver_capturas(historia_id: str) -> Resultado:
        """Lista las capturas de pantalla clave de una historia, con reunión, minuto y
        descripción."""
        args = ArgsHistoria(historia_id=historia_id)
        capturas = en_solo_lectura(
            fabrica, lambda c: repositorios.obtener_capturas(c, args.historia_id)
        )
        return _resultado("ver_capturas", args, [c.model_dump(mode="json") for c in capturas])

    return [listar_historias, obtener_historia, buscar, ver_capturas]
