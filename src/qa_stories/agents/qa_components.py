"""Los 7 componentes del agente de QA, como middlewares de ``create_agent``.

En vez de un ReAct "desnudo" (modelo ↔ herramientas), el agente se arma con los
componentes de un sistema agéntico. Cada uno es un middleware y sus ganchos
aparecen como nodos propios en LangGraph Studio (``uv run langgraph dev``):

=============  ==============================  =====================================
Componente     Middleware (nodo en Studio)     Qué hace
=============  ==============================  =====================================
Memory         ``Memoria``                     Qué recuerda el modelo de turnos previos.
Goal           ``Objetivo.before_agent``       Fija la pregunta y cuándo está resuelta.
Coordinate     ``Coordinacion.before_agent``   Lee las marcas del pipeline (estigmergia).
Sense          ``Percepcion.*``                Percibe la pregunta y lo observado.
Plan           ``Planificacion.before_agent``  El modelo propone qué consultar.
Reason         ``Razonamiento`` (nodo model)   Decide la siguiente acción; tope de rondas.
Act            ``Accion`` (nodo tools)         Ejecuta herramientas de solo lectura.
=============  ==============================  =====================================

Cada gancho tiene versión síncrona y asíncrona (``awrap_*``, ``abefore_agent``):
la API y la CLI usan ``stream()``, pero ``langgraph dev`` (Studio) ejecuta el
grafo con ``astream()``, y LangChain exige la versión ``a*`` de los ``wrap_*``.
La lógica vive en un método auxiliar común para que ambas no se desincronicen.

Frontera agente / código: solo **Plan** y **Reason** llaman al modelo. Los demás
componentes son código determinista: preparan lo que el modelo ve, ponen los
límites y registran lo que pasó. Ninguno escribe en la base: la coordinación es
de **lectura** de marcas que dejó el pipeline (ver ``MarcasDelEntorno``).
"""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain.agents.middleware.types import ModelCallResult
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from qa_stories.domain.models import find_story_ids
from qa_stories.persistence.repositories import EnvironmentMarks, ToolUse

log = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"
QA_PROMPT_PATH = PROMPTS_DIR / "qa.md"
PLAN_PROMPT_PATH = PROMPTS_DIR / "planner.md"

ToolName = Literal[
    "list_stories",
    "get_story",
    "search",
    "get_screenshots",
    "see_moment",
    "analyze_screen",
    "listen_clip",
]

_TYPE_HINTS: dict[str, re.Pattern[str]] = {
    "screen": re.compile(r"pantalla|mostr|captura|vista|se ve", re.IGNORECASE),
    "voice": re.compile(r"dij|habl|coment|mencion|explic", re.IGNORECASE),
}


# --- Estado del agente ------------------------------------------------------------------------


class QaGoal(BaseModel):
    question: str
    done_criterion: str


class QaPerception(BaseModel):
    mentioned_stories: list[str] = []
    mentioned_meetings: list[str] = []
    type_hints: list[str] = []
    observations: list[str] = []


class PlanStep(BaseModel):
    tool_use: ToolName
    purpose: str = Field(description="Qué se espera averiguar con este paso")


class QaPlan(BaseModel):
    """Plan propuesto por el modelo. Es una guía: el razonamiento puede desviarse."""

    steps: list[PlanStep] = Field(default_factory=list, max_length=6)
    note: str | None = Field(default=None, description="Aclaración breve, si hace falta")


def _accumulate(actual: list[ToolUse] | None, new_items: list[ToolUse] | None) -> list[ToolUse]:
    """Reductor: ``None`` reinicia (al empezar un turno); una lista se agrega."""
    return [] if new_items is None else [*(actual or []), *new_items]


class QaState(AgentState[Any]):
    goal: NotRequired[QaGoal]
    perception: NotRequired[QaPerception]
    marks: NotRequired[EnvironmentMarks]
    alerts: NotRequired[list[str]]
    plan: NotRequired[QaPlan]
    rounds: NotRequired[int]
    tools_used: NotRequired[Annotated[list[ToolUse] | None, _accumulate]]


# --- Ayudas --------------------------------------------------------------------------------


def text_of(message: BaseMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in message.content)


def _turn_start(messages: list[AnyMessage]) -> int:
    """Índice de la última pregunta del usuario: ahí empieza el turno actual."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return index
    return 0


def _turn_rounds(messages: list[AnyMessage]) -> int:
    """Cuántas veces respondió ya el modelo en este turno."""
    return sum(isinstance(m, AIMessage) for m in messages[_turn_start(messages) :])


def summarize_marks(marks: EnvironmentMarks) -> str:
    lines = [
        f"- Reunión {r.id} ({r.meeting_date}): historias {', '.join(r.stories) or 'ninguna'}"
        for r in marks.meetings
    ]
    lines += [
        f"- {h.id}: {h.title} (reuniones: {', '.join(h.meetings)})"
        + (" [revisión]" if h.in_review else "")
        for h in marks.stories
    ]
    lines.append(f"- Tramos sin historia asignada: {marks.unassigned_spans}")
    return "\n".join(lines)


# --- Memory -------------------------------------------------------------------------------------


class Memory(AgentMiddleware[QaState, Any]):
    """**Memory** de corto plazo: los mensajes de la conversación (el hilo).

    La conversación guardada en ``conversaciones_qa.mensajes`` es el contexto: la
    API la carga y se la pasa al agente en cada pregunta (la web permite retomar
    una conversación anterior). Del turno actual el modelo ve todo (pregunta,
    llamadas y resultados); de los turnos anteriores, solo preguntas y respuestas
    finales: los resultados de herramientas pasados no se reenvían, el agente
    puede volver a consultar y el contexto no crece sin control.

    Largo plazo (lo que cruza conversaciones) no hay como memoria del agente: lo
    durable son las historias en la base, que el agente consulta con herramientas.
    Quien persiste la conversación es la API, nunca el agente.
    """

    state_schema = QaState

    @staticmethod
    def _remember(request: ModelRequest[Any]) -> ModelRequest[Any]:
        messages = request.messages
        start = _turn_start(messages)
        previous = [
            m
            for m in messages[:start]
            if isinstance(m, HumanMessage)
            or (isinstance(m, AIMessage) and not m.tool_calls and text_of(m))
        ]
        return request.override(messages=[*previous, *messages[start:]])

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelCallResult[Any]:
        return handler(self._remember(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelCallResult[Any]:
        return await handler(self._remember(request))


# --- Goal --------------------------------------------------------------------------------------


class Goal(AgentMiddleware[QaState, Any]):
    """**Goal.** Fija qué hay que resolver y cuándo se considera resuelto.

    Reinicia lo propio del turno (rondas y herramientas usadas), porque con un
    *checkpointer* (Studio) el estado sobrevive entre turnos.
    """

    state_schema = QaState

    def before_agent(self, state: QaState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        messages = state["messages"]
        question = text_of(messages[_turn_start(messages)]) if messages else ""
        return {
            "goal": QaGoal(
                question=question,
                done_criterion=(
                    "Responder citando reunión y minuto de cada dato, o decir exactamente "
                    '"No se habló de eso en las reuniones registradas." si las herramientas '
                    "no devuelven nada pertinente."
                ),
            ),
            "rounds": 0,
            "tools_used": None,
        }


# --- Coordinate --------------------------------------------------------------------------------


class Coordinate(AgentMiddleware[QaState, Any]):
    """**Coordinate**, por estigmergia: sin mensajes entre agentes.

    El estructurador y el pipeline dejan marcas en Postgres/pgvector (reuniones,
    historias, revisiones, tramos sin historia, modelo de los embeddings). Este
    componente las lee en solo lectura y las convierte en alertas para orientar
    al agente; por ejemplo, si los fragmentos se generaron con otro modelo de
    embeddings, la búsqueda semántica no encontrará nada.
    """

    state_schema = QaState

    def __init__(self, marks_reader: Callable[[], EnvironmentMarks], embeddings_model: str) -> None:
        super().__init__()
        self._marks_reader = marks_reader
        self._embedding_model_name = embeddings_model

    def before_agent(self, state: QaState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        return self._coordinate(self._marks_reader())

    async def abefore_agent(self, state: QaState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        # La lectura es psycopg síncrono: en un hilo para no bloquear el servidor.
        return self._coordinate(await asyncio.to_thread(self._marks_reader))

    def _coordinate(self, marks: EnvironmentMarks) -> dict[str, Any]:
        alerts: list[str] = []
        if not marks.meetings:
            alerts.append("La base no tiene reuniones registradas.")
        if marks.embedding_models and self._embedding_model_name not in marks.embedding_models:
            alerts.append(
                f"Los fragmentos se indexaron con {', '.join(marks.embedding_models)} y la "
                f"búsqueda usa {self._embedding_model_name}: `search` no encontrará resultados. "
                "Usa list_stories y get_story."
            )
        if any(h.in_review for h in marks.stories):
            alerts.append("Hay historias con registros marcados para revisión.")
        return {"marks": marks, "alerts": alerts}


# --- Sense ---------------------------------------------------------------------------------------


class Sense(AgentMiddleware[QaState, Any]):
    """**Sense.** Percibe la pregunta al empezar y lo observado antes de cada ronda.

    Determinista: extrae IDs de historia y de reunión, pistas de si preguntan por
    lo dicho o lo mostrado, y un resumen de lo que devolvieron las herramientas
    (incluidos los resultados vacíos, que importan para no inventar).
    """

    state_schema = QaState

    def before_agent(self, state: QaState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        goal = state.get("goal")
        question = goal.question if goal else ""
        marks = state.get("marks")
        meetings = [r.id for r in marks.meetings] if marks else []
        # Named with context ("historia 172301", "HU-7"), or a registered ID
        # written bare ("¿y la 172301?"). A bare number alone could be anything.
        known = [s.id for s in marks.stories] if marks else []
        mentioned = set(find_story_ids(question)) | {
            story_id
            for story_id in known
            if re.search(rf"(?<![\w-]){re.escape(story_id)}\b", question, re.IGNORECASE)
        }
        return {
            "perception": QaPerception(
                mentioned_stories=sorted(mentioned),
                mentioned_meetings=[r for r in meetings if r.lower() in question.lower()],
                type_hints=[t for t, pattern in _TYPE_HINTS.items() if pattern.search(question)],
            )
        }

    def before_model(self, state: QaState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        used = state.get("tools_used") or []
        if not used:
            return None
        observations = [
            f"{h.name}({json.dumps(h.arguments, ensure_ascii=False)}): "
            + (f"error: {h.error}" if h.error else f"{h.results} resultado(s)")
            for h in used
        ]
        perception = state.get("perception") or QaPerception()
        return {"perception": perception.model_copy(update={"observations": observations})}


# --- Plan ---------------------------------------------------------------------------------------


class Plan(AgentMiddleware[QaState, Any]):
    """**Plan.** El modelo propone qué consultar antes de empezar.

    Salida estructurada (``QaPlan``, Pydantic). El plan es una guía: si el modelo
    devuelve algo inválido, se registra la advertencia y el agente sigue sin plan
    (lo que responda igual se apoya solo en herramientas). Un error del proveedor
    sí corta la ejecución.
    """

    state_schema = QaState

    def __init__(self, model: BaseChatModel, tools: list[BaseTool], max_llm_retries: int) -> None:
        super().__init__()
        # ``json_schema`` (``response_format``) y no ``function_calling``: este último
        # fuerza la herramienta con ``tool_choice``, y modelos como Claude Sonnet 5.5
        # responden 400 ("tool_choice ... not supported") en todos los proveedores.
        # The schema as a dict, not the class: with the class, LangChain leaves the parsed
        # QaPlan inside the message, and serializing that message (streaming, traces)
        # raised a Pydantic warning. The dict output is validated by _validate anyway.
        structured: Runnable[Any, Any] = model.with_structured_output(
            QaPlan.model_json_schema(), method="json_schema"
        )
        self._planner = (
            structured.with_retry(stop_after_attempt=max_llm_retries + 1)
            if max_llm_retries > 0
            else structured
        )
        catalog = "\n".join(f"- `{h.name}`: {h.description}" for h in tools)
        self._prompt = (
            PLAN_PROMPT_PATH.read_text(encoding="utf-8").rstrip()
            + f"\n\n## Herramientas disponibles\n\n{catalog}\n"
        )

    def _messages(self, state: QaState) -> list[BaseMessage]:
        goal = state.get("goal")
        perception = state.get("perception") or QaPerception()
        marks = state.get("marks")
        context = "\n\n".join(
            [
                f"## Pregunta\n\n{goal.question if goal else ''}",
                f"## Percepción\n\n{perception.model_dump_json(indent=2)}",
                "## Alertas\n\n" + "\n".join(f"- {a}" for a in state.get("alerts") or []),
                f"## Marcas del entorno\n\n{summarize_marks(marks) if marks else '(ninguna)'}",
            ]
        )
        return [SystemMessage(content=self._prompt), HumanMessage(content=context)]

    @staticmethod
    def _validate(raw: Any) -> QaPlan:
        return raw if isinstance(raw, QaPlan) else QaPlan.model_validate(raw)

    @staticmethod
    def _without_plan(error: Exception) -> dict[str, Any]:
        log.warning("plan inválido; el agente sigue sin plan", extra={"error": str(error)})
        return {"plan": QaPlan(note=f"No se pudo planificar: {error}")}

    def before_agent(self, state: QaState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        try:
            return {"plan": self._validate(self._planner.invoke(self._messages(state)))}
        except (OutputParserException, ValidationError) as error:
            return self._without_plan(error)

    async def abefore_agent(self, state: QaState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        try:
            raw = await self._planner.ainvoke(self._messages(state))
            return {"plan": self._validate(raw)}
        except (OutputParserException, ValidationError) as error:
            return self._without_plan(error)


def was_truncated(message: AIMessage) -> bool:
    """``True`` si el modelo dejó de escribir porque llegó a ``max_tokens``.

    OpenRouter lo informa con ``finish_reason="length"``. En streaming, LangChain
    concatena los campos de texto de cada trozo, así que puede llegar como
    ``"lengthlength"``: se busca la palabra en vez de comparar el valor exacto.
    """
    meta = message.response_metadata
    return any(
        "length" in str(meta.get(key) or "")
        for key in ("finish_reason", "normalized_finish_reason")
    )


# Asked when an answer was cut by QA_MAX_TOKENS_QA. The code decides to continue and
# how many times (QA_MAX_CONTINUACIONES_QA), not the model.
CONTINUE_PROMPT = (
    "Tu respuesta anterior se cortó por el límite de longitud. Continúa exactamente donde "
    "quedó, sin repetir nada, sin volver a empezar y sin introducción."
)


def _merge_answer(first: AIMessage, more: AIMessage) -> AIMessage:
    """One answer from a cut one and its continuation: the text joined, the metadata of
    the last part (so a finished continuation is not flagged as cut)."""
    usage = None
    if first.usage_metadata and more.usage_metadata:
        usage = {
            key: first.usage_metadata[key] + more.usage_metadata[key]
            for key in ("input_tokens", "output_tokens", "total_tokens")
        }
    return AIMessage(
        content=text_of(first) + text_of(more),
        id=first.id,
        response_metadata=more.response_metadata,
        usage_metadata=usage,
    )


# --- Reason ------------------------------------------------------------------------------------


class Reason(AgentMiddleware[QaState, Any]):
    """**Reason.** Lo que el modelo ve en cada ronda y el tope del bucle.

    Arma el prompt de sistema con las instrucciones (``prompts/qa.md``) más el
    objetivo, el plan, la percepción y las alertas. Lleva la cuenta de rondas:
    en la ronda ``max_rondas`` no ofrece herramientas, así que el modelo tiene que
    responder con lo que ya consultó y **el ciclo siempre termina**. El tope lo
    decide el código (``QA_MAX_RONDAS_QA``), no el modelo.
    """

    state_schema = QaState

    def __init__(
        self, max_rounds: int, specialists_brief: str = "", max_continuations: int = 0
    ) -> None:
        super().__init__()
        self._max_rounds = max_rounds
        self._max_continuations = max_continuations
        self._instructions = QA_PROMPT_PATH.read_text(encoding="utf-8").rstrip()
        # Models the orchestrator may pick for its specialists, and the limits.
        if specialists_brief:
            self._instructions += f"\n\n{specialists_brief}"

    def before_model(self, state: QaState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        return {"rounds": _turn_rounds(state["messages"]) + 1}

    def system_prompt(self, state: QaState, last: bool) -> str:
        sections = [self._instructions]
        if goal := state.get("goal"):
            sections.append(f"## Objetivo\n\n{goal.done_criterion}")
        if (plan := state.get("plan")) and plan.steps:
            steps = "\n".join(
                f"{i}. `{p.tool_use}`: {p.purpose}" for i, p in enumerate(plan.steps, 1)
            )
            sections.append(f"## Plan sugerido (puedes desviarte)\n\n{steps}")
        if (perception := state.get("perception")) and perception.observations:
            sections.append(
                "## Lo observado hasta ahora\n\n"
                + "\n".join(f"- {o}" for o in perception.observations)
            )
        if alerts := state.get("alerts"):
            sections.append("## Alertas\n\n" + "\n".join(f"- {a}" for a in alerts))
        if last:
            sections.append(
                "## Última ronda\n\nYa no hay herramientas disponibles: responde ahora con "
                "lo que consultaste."
            )
        return "\n\n".join(sections)

    def _prepare(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        state: QaState = request.state  # type: ignore[assignment]
        round_number = state.get("rounds") or _turn_rounds(request.messages) + 1
        last = round_number >= self._max_rounds
        updates: dict[str, Any] = {
            "system_message": SystemMessage(content=self.system_prompt(state, last))
        }
        if last:
            updates["tools"] = []
        return request.override(**updates)

    def _cut_answer(self, response: ModelResponse[Any]) -> AIMessage | None:
        last = response.result[-1] if response.result else None
        if isinstance(last, AIMessage) and not last.tool_calls and was_truncated(last):
            return last
        return None

    def _continuation(self, request: ModelRequest[Any], cut: AIMessage) -> ModelRequest[Any]:
        # No tools: a continuation only finishes the text it was writing.
        return request.override(
            messages=[*request.messages, cut, HumanMessage(content=CONTINUE_PROMPT)], tools=[]
        )

    @staticmethod
    def _replace_last(response: ModelResponse[Any], answer: AIMessage) -> ModelResponse[Any]:
        return ModelResponse(
            result=[*response.result[:-1], answer],
            structured_response=response.structured_response,
        )

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelCallResult[Any]:
        request = self._prepare(request)
        response = handler(request)
        # A long answer cut by the token cap continues where it stopped. The text keeps
        # streaming from the same node, so the web shows one answer.
        for _ in range(self._max_continuations):
            cut = self._cut_answer(response)
            if cut is None:
                break
            log.info("respuesta cortada por el tope de tokens: el agente continúa")
            more = handler(self._continuation(request, cut))
            response = self._replace_last(response, _merge_answer(cut, _last_ai(more)))
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelCallResult[Any]:
        request = self._prepare(request)
        response = await handler(request)
        for _ in range(self._max_continuations):
            cut = self._cut_answer(response)
            if cut is None:
                break
            log.info("respuesta cortada por el tope de tokens: el agente continúa")
            more = await handler(self._continuation(request, cut))
            response = self._replace_last(response, _merge_answer(cut, _last_ai(more)))
        return response


def _last_ai(response: ModelResponse[Any]) -> AIMessage:
    last = response.result[-1] if response.result else None
    return last if isinstance(last, AIMessage) else AIMessage(content="")


# --- Act ---------------------------------------------------------------------------------------


class Act(AgentMiddleware[QaState, Any]):
    """**Act.** Envuelve cada ejecución de herramienta y deja su registro en el estado.

    El registro (``HerramientaUsada``) sale del artefacto de la herramienta; si la
    llamada falló (argumentos inválidos, herramienta inexistente), se registra el
    error que vio el modelo. Las herramientas son de solo lectura.
    """

    state_schema = QaState

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        return self._record(request, handler(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        return self._record(request, await handler(request))

    @staticmethod
    def _record(
        request: ToolCallRequest, reply: ToolMessage | Command[Any]
    ) -> ToolMessage | Command[Any]:
        if not isinstance(reply, ToolMessage):
            return reply
        call = request.tool_call
        if isinstance(reply.artifact, ToolUse):
            record = reply.artifact
        else:
            record = ToolUse(
                name=call["name"],
                arguments=dict(call["args"]),
                error=text_of(reply) if reply.status == "error" else None,
            )
        return Command(update={"messages": [reply], "tools_used": [record]})
