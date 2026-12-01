"""Agente 2: QA (RF-10). El único agente del proyecto que necesita ser agéntico.

Responde preguntas sobre las historias consultando la base **solo con
herramientas de lectura**. Se arma con ``create_agent`` de LangChain (un grafo
LangGraph) más los 7 componentes de ``componentes_qa`` como middlewares.

Frontera agente / código:

- **El modelo decide** el plan, qué herramientas usar, con qué argumentos y qué
  responder.
- **El código ejecuta**: corre las herramientas pedidas, reintenta fallos
  transitorios y pone el tope de rondas. No hay orquestador de agentes: el grafo
  es el ciclo de *este* agente.
- **El agente no escribe nada.** Emite eventos; quien lo llama (API o CLI)
  decide qué guardar. Guardar la conversación es trabajo de la API.

Eventos emitidos (sirven para el streaming de ``POST /chat``):

- ``EventoTexto``: un trozo de la respuesta, a medida que el modelo la escribe.
- ``EventoHerramienta``: una herramienta que se acaba de ejecutar.
- ``EventoFin``: la respuesta completa, las herramientas usadas y el consumo.

Depuración: ``uv run langgraph dev`` carga ``crear_grafo_dev`` (ver
``langgraph.json``) y muestra cada componente como un nodo.
"""

from collections.abc import Callable, Iterator
from typing import Any, Literal, cast

import psycopg
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRetryMiddleware, ToolRetryMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from qa_historias.agentes.cliente import (
    ERRORES_DEL_PROVEEDOR,
    ConsumoLLM,
    ErrorDelModelo,
    NombreAgente,
    RegistroConsumo,
)
from qa_historias.agentes.componentes_qa import (
    Accion,
    Coordinacion,
    EstadoQA,
    Memoria,
    Objetivo,
    Percepcion,
    Planificacion,
    Razonamiento,
    texto_de,
)
from qa_historias.agentes.herramientas_qa import FabricaConexion, leer_marcas
from qa_historias.persistencia.embeddings import ErrorDeEmbeddings
from qa_historias.persistencia.repositorios import (
    HerramientaUsada,
    MarcasDelEntorno,
    MensajeConversacion,
)

NOMBRE_AGENTE: NombreAgente = "qa"
NODO_MODELO = "model"  # nombre del nodo del modelo en el grafo de create_agent

AgenteQA = CompiledStateGraph[Any, Any, Any, Any]


class EventoTexto(BaseModel):
    tipo: Literal["texto"] = "texto"
    texto: str


class EventoHerramienta(BaseModel):
    tipo: Literal["herramienta"] = "herramienta"
    herramienta: HerramientaUsada


class EventoFin(BaseModel):
    tipo: Literal["fin"] = "fin"
    texto: str
    herramientas: list[HerramientaUsada]
    consumo: list[ConsumoLLM]
    rondas: int


EventoAgente = EventoTexto | EventoHerramienta | EventoFin


def construir_agente(
    modelo: BaseChatModel,
    herramientas: list[BaseTool],
    fabrica: FabricaConexion,
    modelo_embeddings: str,
    max_rondas: int,
    max_reintentos_llm: int = 0,
    lector_marcas: Callable[[], MarcasDelEntorno] | None = None,
) -> AgenteQA:
    """El grafo del agente: ``create_agent`` + los 7 componentes + reintentos.

    El orden de la lista importa: los ``before_agent`` corren en este orden
    (Objetivo → Coordinación → Percepción → Plan) y, en ``wrap_model_call``, el
    primero envuelve a los siguientes (Memoria filtra → Razonamiento arma el
    prompt → los reintentos rodean la llamada real).
    """
    middlewares: list[AgentMiddleware[Any, Any]] = [
        Memoria(),
        Objetivo(),
        Coordinacion(lector_marcas or (lambda: leer_marcas(fabrica)), modelo_embeddings),
        Percepcion(),
        Planificacion(modelo, herramientas, max_reintentos_llm),
        Razonamiento(max_rondas),
        Accion(),
    ]
    if max_reintentos_llm > 0:
        middlewares.append(
            ModelRetryMiddleware(
                max_retries=max_reintentos_llm,
                retry_on=ERRORES_DEL_PROVEEDOR,  # type: ignore[arg-type]
                on_failure="error",
            )
        )
    # Fallos transitorios de la base o del proveedor de embeddings. Siempre activo:
    # aun con 0 reintentos, el error vuelve al modelo como resultado de la
    # herramienta en lugar de romper la conversación.
    middlewares.append(
        ToolRetryMiddleware(
            max_retries=max_reintentos_llm,
            retry_on=(psycopg.OperationalError, ErrorDeEmbeddings),
            on_failure="continue",
        )
    )
    return create_agent(
        modelo,
        herramientas,
        middleware=middlewares,
        state_schema=EstadoQA,
        name="agente_qa",
    )


def _historial(previos: list[MensajeConversacion]) -> list[BaseMessage]:
    """Solo el texto de los turnos anteriores (la API guarda pregunta y respuesta)."""
    return [
        HumanMessage(content=m.texto) if m.rol == "usuario" else AIMessage(content=m.texto)
        for m in previos
    ]


def responder(
    pregunta: str,
    previos: list[MensajeConversacion],
    agente: AgenteQA,
    metadatos: dict[str, Any] | None = None,
) -> Iterator[EventoAgente]:
    registro = RegistroConsumo(NOMBRE_AGENTE)
    config = RunnableConfig(
        callbacks=[registro],
        run_name="agente_qa",
        tags=[f"agente:{NOMBRE_AGENTE}"],
        metadata=metadatos or {},
    )
    entrada = {"messages": [*_historial(previos), HumanMessage(content=pregunta)]}
    texto_total: list[str] = []
    usadas: list[HerramientaUsada] = []
    rondas = 0

    try:
        for parte in agente.stream(entrada, config, stream_mode=["messages", "updates"]):
            # Con varios modos, cada parte es (modo, dato).
            modo, dato = cast(tuple[str, Any], parte)
            if modo == "messages":
                trozo, meta = dato
                # Solo el texto del nodo del modelo: el planificador también llama al
                # modelo, pero su salida no es parte de la respuesta.
                if meta.get("langgraph_node") == NODO_MODELO and isinstance(trozo, AIMessageChunk):
                    texto = texto_de(trozo)
                    if texto:
                        texto_total.append(texto)
                        yield EventoTexto(texto=texto)
                continue
            for nodo, cambios in dato.items():
                if not isinstance(cambios, dict):
                    continue
                for usada in cambios.get("herramientas_usadas") or []:
                    usadas.append(usada)
                    yield EventoHerramienta(herramienta=usada)
                if "rondas" in cambios and cambios["rondas"]:
                    rondas = cambios["rondas"]
                if nodo == NODO_MODELO:
                    ultimo = (cambios.get("messages") or [None])[-1]
                    # Texto previo a pedir herramientas: se separa de lo que siga.
                    if isinstance(ultimo, AIMessage) and ultimo.tool_calls and texto_de(ultimo):
                        texto_total.append("\n\n")
    except ERRORES_DEL_PROVEEDOR as error:
        raise ErrorDelModelo(f"Falló la llamada al modelo del agente de QA: {error}") from error

    yield EventoFin(
        texto="".join(texto_total),
        herramientas=usadas,
        consumo=registro.consumos,
        rondas=rondas,
    )


def crear_grafo_dev(config: RunnableConfig) -> AgenteQA:
    """Punto de entrada de ``uv run langgraph dev`` (ver ``langgraph.json``).

    Arma el agente con el modelo, los embeddings y la base reales de ``.env``.
    Cada herramienta abre su propia conexión. La persistencia del hilo la pone
    el servidor de LangGraph, por eso aquí no hay *checkpointer*.
    """
    # Importes locales: solo este punto de entrada construye servicios reales.
    from qa_historias.agentes.cliente import crear_modelo_chat
    from qa_historias.agentes.herramientas_qa import crear_herramientas
    from qa_historias.config import Configuracion, activar_trazas
    from qa_historias.persistencia.db import conectar
    from qa_historias.persistencia.embeddings import EmbeddingsRemotos

    activar_trazas()
    configuracion = Configuracion()
    url = configuracion.requerir("database_url")

    def fabrica() -> psycopg.Connection[tuple[Any, ...]]:
        return conectar(url)

    embeddings = EmbeddingsRemotos.desde_configuracion(configuracion)
    return construir_agente(
        crear_modelo_chat(configuracion, NOMBRE_AGENTE),
        crear_herramientas(fabrica, embeddings),
        fabrica,
        embeddings.modelo,
        configuracion.max_rondas_qa,
        configuracion.max_reintentos_llm,
    )
