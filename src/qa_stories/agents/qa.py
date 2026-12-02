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

from qa_stories.agents.client import (
    PROVIDER_ERRORS,
    AgentName,
    LlmUsage,
    ModelError,
    UsageRecorder,
)
from qa_stories.agents.qa_components import (
    Act,
    Coordinate,
    Goal,
    Memory,
    Plan,
    QaState,
    Reason,
    Sense,
    text_of,
)
from qa_stories.agents.qa_tools import ConnectionFactory, read_marks
from qa_stories.persistence.embeddings import EmbeddingsError
from qa_stories.persistence.repositories import (
    ConversationMessage,
    EnvironmentMarks,
    ToolUse,
)

AGENT_NAME: AgentName = "qa"
MODEL_NODE = "model"  # nombre del nodo del modelo en el grafo de create_agent

QaAgent = CompiledStateGraph[Any, Any, Any, Any]


class TextEvent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ToolEvent(BaseModel):
    type: Literal["tool"] = "tool"
    tool_use: ToolUse


class EndEvent(BaseModel):
    type: Literal["end"] = "end"
    text: str
    tools: list[ToolUse]
    usage: list[LlmUsage]
    rounds: int


AgentEvent = TextEvent | ToolEvent | EndEvent


def build_agent(
    model: BaseChatModel,
    tools: list[BaseTool],
    factory: ConnectionFactory,
    modelo_embeddings: str,
    max_rounds: int,
    max_reintentos_llm: int = 0,
    marks_reader: Callable[[], EnvironmentMarks] | None = None,
) -> QaAgent:
    """El grafo del agente: ``create_agent`` + los 7 componentes + reintentos.

    El orden de la lista importa: los ``before_agent`` corren en este orden
    (Objetivo → Coordinación → Percepción → Plan) y, en ``wrap_model_call``, el
    primero envuelve a los siguientes (Memoria filtra → Razonamiento arma el
    prompt → los reintentos rodean la llamada real).
    """
    middlewares: list[AgentMiddleware[Any, Any]] = [
        Memory(),
        Goal(),
        Coordinate(marks_reader or (lambda: read_marks(factory)), modelo_embeddings),
        Sense(),
        Plan(model, tools, max_reintentos_llm),
        Reason(max_rounds),
        Act(),
    ]
    if max_reintentos_llm > 0:
        middlewares.append(
            ModelRetryMiddleware(
                max_retries=max_reintentos_llm,
                retry_on=PROVIDER_ERRORS,  # type: ignore[arg-type]
                on_failure="error",
            )
        )
    # Fallos transitorios de la base o del proveedor de embeddings. Siempre activo:
    # aun con 0 reintentos, el error vuelve al modelo como resultado de la
    # herramienta en lugar de romper la conversación.
    middlewares.append(
        ToolRetryMiddleware(
            max_retries=max_reintentos_llm,
            retry_on=(psycopg.OperationalError, EmbeddingsError),
            on_failure="continue",
        )
    )
    return create_agent(
        model,
        tools,
        middleware=middlewares,
        state_schema=QaState,
        name="agente_qa",
    )


def _history(previous: list[ConversationMessage]) -> list[BaseMessage]:
    """Solo el texto de los turnos anteriores (la API guarda pregunta y respuesta)."""
    return [
        HumanMessage(content=m.text) if m.role == "user" else AIMessage(content=m.text)
        for m in previous
    ]


def respond(
    question: str,
    previous: list[ConversationMessage],
    agent: QaAgent,
    run_metadata: dict[str, Any] | None = None,
) -> Iterator[AgentEvent]:
    record = UsageRecorder(AGENT_NAME)
    config = RunnableConfig(
        callbacks=[record],
        run_name="agente_qa",
        tags=[f"agente:{AGENT_NAME}"],
        metadata=run_metadata or {},
    )
    agent_input = {"messages": [*_history(previous), HumanMessage(content=question)]}
    text_parts: list[str] = []
    used: list[ToolUse] = []
    rounds = 0

    try:
        for part in agent.stream(agent_input, config, stream_mode=["messages", "updates"]):
            # Con varios modos, cada parte es (modo, dato).
            modo, item = cast(tuple[str, Any], part)
            if modo == "messages":
                piece, meta = item
                # Solo el texto del nodo del modelo: el planificador también llama al
                # modelo, pero su salida no es parte de la respuesta.
                if meta.get("langgraph_node") == MODEL_NODE and isinstance(piece, AIMessageChunk):
                    text = text_of(piece)
                    if text:
                        text_parts.append(text)
                        yield TextEvent(text=text)
                continue
            for nodo, updates in item.items():
                if not isinstance(updates, dict):
                    continue
                for used_tool in updates.get("tools_used") or []:
                    used.append(used_tool)
                    yield ToolEvent(tool_use=used_tool)
                if "rounds" in updates and updates["rounds"]:
                    rounds = updates["rounds"]
                if nodo == MODEL_NODE:
                    last_item = (updates.get("messages") or [None])[-1]
                    # Texto previo a pedir herramientas: se separa de lo que siga.
                    if (
                        isinstance(last_item, AIMessage)
                        and last_item.tool_calls
                        and text_of(last_item)
                    ):
                        text_parts.append("\n\n")
    except PROVIDER_ERRORS as error:
        raise ModelError(f"Falló la llamada al modelo del agente de QA: {error}") from error

    yield EndEvent(
        text="".join(text_parts),
        tools=used,
        usage=record.usages,
        rounds=rounds,
    )


def create_dev_graph(config: RunnableConfig) -> QaAgent:
    """Punto de entrada de ``uv run langgraph dev`` (ver ``langgraph.json``).

    Arma el agente con el modelo, los embeddings y la base reales de ``.env``.
    Cada herramienta abre su propia conexión. La persistencia del hilo la pone
    el servidor de LangGraph, por eso aquí no hay *checkpointer*.
    """
    # Importes locales: solo este punto de entrada construye servicios reales.
    from qa_stories.agents.client import create_chat_model
    from qa_stories.agents.qa_tools import create_tools
    from qa_stories.config import Configuracion, activar_trazas
    from qa_stories.persistence.db import connect
    from qa_stories.persistence.embeddings import RemoteEmbeddings

    activar_trazas()
    configuracion = Configuracion()
    url = configuracion.requerir("database_url")

    def factory() -> psycopg.Connection[tuple[Any, ...]]:
        return connect(url)

    embeddings = RemoteEmbeddings.from_config(configuracion)
    return build_agent(
        create_chat_model(configuracion, AGENT_NAME),
        create_tools(factory, embeddings),
        factory,
        embeddings.model,
        configuracion.max_rondas_qa,
        configuracion.max_reintentos_llm,
    )
