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

from qa_historias.dominio.modelos import PATRON_HISTORIA_ID
from qa_historias.persistencia.repositorios import HerramientaUsada, MarcasDelEntorno

log = logging.getLogger(__name__)

DIR_PROMPTS = Path(__file__).parent / "prompts"
RUTA_PROMPT_QA = DIR_PROMPTS / "qa.md"
RUTA_PROMPT_PLAN = DIR_PROMPTS / "planificador.md"

NombreHerramienta = Literal["listar_historias", "obtener_historia", "buscar", "ver_capturas"]

# El patrón del dominio está anclado (^…$) para validar un ID completo; aquí se
# buscan IDs dentro de un texto libre.
_ID_HISTORIA = re.compile(PATRON_HISTORIA_ID.removeprefix("^").removesuffix("$"), re.IGNORECASE)
_PISTAS_TIPO: dict[str, re.Pattern[str]] = {
    "pantalla": re.compile(r"pantalla|mostr|captura|vista|se ve", re.IGNORECASE),
    "voz": re.compile(r"dij|habl|coment|mencion|explic", re.IGNORECASE),
}


# --- Estado del agente ------------------------------------------------------------------------


class ObjetivoQA(BaseModel):
    pregunta: str
    criterio_terminado: str


class PercepcionQA(BaseModel):
    historias_mencionadas: list[str] = []
    reuniones_mencionadas: list[str] = []
    pistas_tipo: list[str] = []
    observaciones: list[str] = []


class PasoPlan(BaseModel):
    herramienta: NombreHerramienta
    proposito: str = Field(description="Qué se espera averiguar con este paso")


class PlanQA(BaseModel):
    """Plan propuesto por el modelo. Es una guía: el razonamiento puede desviarse."""

    pasos: list[PasoPlan] = Field(default_factory=list, max_length=6)
    nota: str | None = Field(default=None, description="Aclaración breve, si hace falta")


def _acumular(
    actual: list[HerramientaUsada] | None, nuevo: list[HerramientaUsada] | None
) -> list[HerramientaUsada]:
    """Reductor: ``None`` reinicia (al empezar un turno); una lista se agrega."""
    return [] if nuevo is None else [*(actual or []), *nuevo]


class EstadoQA(AgentState[Any]):
    objetivo: NotRequired[ObjetivoQA]
    percepcion: NotRequired[PercepcionQA]
    marcas: NotRequired[MarcasDelEntorno]
    alertas: NotRequired[list[str]]
    plan: NotRequired[PlanQA]
    rondas: NotRequired[int]
    herramientas_usadas: NotRequired[Annotated[list[HerramientaUsada] | None, _acumular]]


# --- Ayudas --------------------------------------------------------------------------------


def texto_de(mensaje: BaseMessage) -> str:
    if isinstance(mensaje.content, str):
        return mensaje.content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in mensaje.content)


def _inicio_turno(mensajes: list[AnyMessage]) -> int:
    """Índice de la última pregunta del usuario: ahí empieza el turno actual."""
    for indice in range(len(mensajes) - 1, -1, -1):
        if isinstance(mensajes[indice], HumanMessage):
            return indice
    return 0


def _rondas_del_turno(mensajes: list[AnyMessage]) -> int:
    """Cuántas veces respondió ya el modelo en este turno."""
    return sum(isinstance(m, AIMessage) for m in mensajes[_inicio_turno(mensajes) :])


def resumir_marcas(marcas: MarcasDelEntorno) -> str:
    lineas = [
        f"- Reunión {r.id} ({r.fecha}): historias {', '.join(r.historias) or 'ninguna'}"
        for r in marcas.reuniones
    ]
    lineas += [
        f"- {h.id}: {h.titulo} (reuniones: {', '.join(h.reuniones)})"
        + (" [revisión]" if h.en_revision else "")
        for h in marcas.historias
    ]
    lineas.append(f"- Tramos sin historia asignada: {marcas.tramos_sin_historia}")
    return "\n".join(lineas)


# --- Memory -------------------------------------------------------------------------------------


class Memoria(AgentMiddleware[EstadoQA, Any]):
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

    state_schema = EstadoQA

    @staticmethod
    def _recordar(request: ModelRequest[Any]) -> ModelRequest[Any]:
        mensajes = request.messages
        inicio = _inicio_turno(mensajes)
        previos = [
            m
            for m in mensajes[:inicio]
            if isinstance(m, HumanMessage)
            or (isinstance(m, AIMessage) and not m.tool_calls and texto_de(m))
        ]
        return request.override(messages=[*previos, *mensajes[inicio:]])

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelCallResult[Any]:
        return handler(self._recordar(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelCallResult[Any]:
        return await handler(self._recordar(request))


# --- Goal --------------------------------------------------------------------------------------


class Objetivo(AgentMiddleware[EstadoQA, Any]):
    """**Goal.** Fija qué hay que resolver y cuándo se considera resuelto.

    Reinicia lo propio del turno (rondas y herramientas usadas), porque con un
    *checkpointer* (Studio) el estado sobrevive entre turnos.
    """

    state_schema = EstadoQA

    def before_agent(self, state: EstadoQA, runtime: Runtime[Any]) -> dict[str, Any] | None:
        mensajes = state["messages"]
        pregunta = texto_de(mensajes[_inicio_turno(mensajes)]) if mensajes else ""
        return {
            "objetivo": ObjetivoQA(
                pregunta=pregunta,
                criterio_terminado=(
                    "Responder citando reunión y minuto de cada dato, o decir exactamente "
                    '"No se habló de eso en las reuniones registradas." si las herramientas '
                    "no devuelven nada pertinente."
                ),
            ),
            "rondas": 0,
            "herramientas_usadas": None,
        }


# --- Coordinate --------------------------------------------------------------------------------


class Coordinacion(AgentMiddleware[EstadoQA, Any]):
    """**Coordinate**, por estigmergia: sin mensajes entre agentes.

    El estructurador y el pipeline dejan marcas en Postgres/pgvector (reuniones,
    historias, revisiones, tramos sin historia, modelo de los embeddings). Este
    componente las lee en solo lectura y las convierte en alertas para orientar
    al agente; por ejemplo, si los fragmentos se generaron con otro modelo de
    embeddings, la búsqueda semántica no encontrará nada.
    """

    state_schema = EstadoQA

    def __init__(
        self, lector_marcas: Callable[[], MarcasDelEntorno], modelo_embeddings: str
    ) -> None:
        super().__init__()
        self._lector_marcas = lector_marcas
        self._modelo_embeddings = modelo_embeddings

    def before_agent(self, state: EstadoQA, runtime: Runtime[Any]) -> dict[str, Any] | None:
        return self._coordinar(self._lector_marcas())

    async def abefore_agent(self, state: EstadoQA, runtime: Runtime[Any]) -> dict[str, Any] | None:
        # La lectura es psycopg síncrono: en un hilo para no bloquear el servidor.
        return self._coordinar(await asyncio.to_thread(self._lector_marcas))

    def _coordinar(self, marcas: MarcasDelEntorno) -> dict[str, Any]:
        alertas: list[str] = []
        if not marcas.reuniones:
            alertas.append("La base no tiene reuniones registradas.")
        if marcas.modelos_embedding and self._modelo_embeddings not in marcas.modelos_embedding:
            alertas.append(
                f"Los fragmentos se indexaron con {', '.join(marcas.modelos_embedding)} y la "
                f"búsqueda usa {self._modelo_embeddings}: `buscar` no encontrará resultados. "
                "Usa listar_historias y obtener_historia."
            )
        if any(h.en_revision for h in marcas.historias):
            alertas.append("Hay historias con registros marcados para revisión.")
        return {"marcas": marcas, "alertas": alertas}


# --- Sense ---------------------------------------------------------------------------------------


class Percepcion(AgentMiddleware[EstadoQA, Any]):
    """**Sense.** Percibe la pregunta al empezar y lo observado antes de cada ronda.

    Determinista: extrae IDs de historia y de reunión, pistas de si preguntan por
    lo dicho o lo mostrado, y un resumen de lo que devolvieron las herramientas
    (incluidos los resultados vacíos, que importan para no inventar).
    """

    state_schema = EstadoQA

    def before_agent(self, state: EstadoQA, runtime: Runtime[Any]) -> dict[str, Any] | None:
        objetivo = state.get("objetivo")
        pregunta = objetivo.pregunta if objetivo else ""
        marcas = state.get("marcas")
        reuniones = [r.id for r in marcas.reuniones] if marcas else []
        return {
            "percepcion": PercepcionQA(
                historias_mencionadas=sorted(
                    {m.group(0).upper() for m in _ID_HISTORIA.finditer(pregunta)}
                ),
                reuniones_mencionadas=[r for r in reuniones if r.lower() in pregunta.lower()],
                pistas_tipo=[t for t, patron in _PISTAS_TIPO.items() if patron.search(pregunta)],
            )
        }

    def before_model(self, state: EstadoQA, runtime: Runtime[Any]) -> dict[str, Any] | None:
        usadas = state.get("herramientas_usadas") or []
        if not usadas:
            return None
        observaciones = [
            f"{h.nombre}({json.dumps(h.argumentos, ensure_ascii=False)}): "
            + (f"error: {h.error}" if h.error else f"{h.resultados} resultado(s)")
            for h in usadas
        ]
        percepcion = state.get("percepcion") or PercepcionQA()
        return {"percepcion": percepcion.model_copy(update={"observaciones": observaciones})}


# --- Plan ---------------------------------------------------------------------------------------


class Planificacion(AgentMiddleware[EstadoQA, Any]):
    """**Plan.** El modelo propone qué consultar antes de empezar.

    Salida estructurada (``PlanQA``, Pydantic). El plan es una guía: si el modelo
    devuelve algo inválido, se registra la advertencia y el agente sigue sin plan
    (lo que responda igual se apoya solo en herramientas). Un error del proveedor
    sí corta la ejecución.
    """

    state_schema = EstadoQA

    def __init__(
        self, modelo: BaseChatModel, herramientas: list[BaseTool], max_reintentos_llm: int
    ) -> None:
        super().__init__()
        # ``json_schema`` (``response_format``) y no ``function_calling``: este último
        # fuerza la herramienta con ``tool_choice``, y modelos como Claude Sonnet 5.5
        # responden 400 ("tool_choice ... not supported") en todos los proveedores.
        estructurado: Runnable[Any, Any] = modelo.with_structured_output(
            PlanQA, method="json_schema"
        )
        self._planificador = (
            estructurado.with_retry(stop_after_attempt=max_reintentos_llm + 1)
            if max_reintentos_llm > 0
            else estructurado
        )
        catalogo = "\n".join(f"- `{h.name}`: {h.description}" for h in herramientas)
        self._prompt = (
            RUTA_PROMPT_PLAN.read_text(encoding="utf-8").rstrip()
            + f"\n\n## Herramientas disponibles\n\n{catalogo}\n"
        )

    def _mensajes(self, state: EstadoQA) -> list[BaseMessage]:
        objetivo = state.get("objetivo")
        percepcion = state.get("percepcion") or PercepcionQA()
        marcas = state.get("marcas")
        contexto = "\n\n".join(
            [
                f"## Pregunta\n\n{objetivo.pregunta if objetivo else ''}",
                f"## Percepción\n\n{percepcion.model_dump_json(indent=2)}",
                "## Alertas\n\n" + "\n".join(f"- {a}" for a in state.get("alertas") or []),
                f"## Marcas del entorno\n\n{resumir_marcas(marcas) if marcas else '(ninguna)'}",
            ]
        )
        return [SystemMessage(content=self._prompt), HumanMessage(content=contexto)]

    @staticmethod
    def _validar(crudo: Any) -> PlanQA:
        return crudo if isinstance(crudo, PlanQA) else PlanQA.model_validate(crudo)

    @staticmethod
    def _sin_plan(error: Exception) -> dict[str, Any]:
        log.warning("plan inválido; el agente sigue sin plan", extra={"error": str(error)})
        return {"plan": PlanQA(nota=f"No se pudo planificar: {error}")}

    def before_agent(self, state: EstadoQA, runtime: Runtime[Any]) -> dict[str, Any] | None:
        try:
            return {"plan": self._validar(self._planificador.invoke(self._mensajes(state)))}
        except (OutputParserException, ValidationError) as error:
            return self._sin_plan(error)

    async def abefore_agent(self, state: EstadoQA, runtime: Runtime[Any]) -> dict[str, Any] | None:
        try:
            crudo = await self._planificador.ainvoke(self._mensajes(state))
            return {"plan": self._validar(crudo)}
        except (OutputParserException, ValidationError) as error:
            return self._sin_plan(error)


# --- Reason ------------------------------------------------------------------------------------


class Razonamiento(AgentMiddleware[EstadoQA, Any]):
    """**Reason.** Lo que el modelo ve en cada ronda y el tope del bucle.

    Arma el prompt de sistema con las instrucciones (``prompts/qa.md``) más el
    objetivo, el plan, la percepción y las alertas. Lleva la cuenta de rondas:
    en la ronda ``max_rondas`` no ofrece herramientas, así que el modelo tiene que
    responder con lo que ya consultó y **el ciclo siempre termina**. El tope lo
    decide el código (``QA_MAX_RONDAS_QA``), no el modelo.
    """

    state_schema = EstadoQA

    def __init__(self, max_rondas: int) -> None:
        super().__init__()
        self._max_rondas = max_rondas
        self._instrucciones = RUTA_PROMPT_QA.read_text(encoding="utf-8").rstrip()

    def before_model(self, state: EstadoQA, runtime: Runtime[Any]) -> dict[str, Any] | None:
        return {"rondas": _rondas_del_turno(state["messages"]) + 1}

    def prompt_de_sistema(self, estado: EstadoQA, ultima: bool) -> str:
        secciones = [self._instrucciones]
        if objetivo := estado.get("objetivo"):
            secciones.append(f"## Objetivo\n\n{objetivo.criterio_terminado}")
        if (plan := estado.get("plan")) and plan.pasos:
            pasos = "\n".join(
                f"{i}. `{p.herramienta}`: {p.proposito}" for i, p in enumerate(plan.pasos, 1)
            )
            secciones.append(f"## Plan sugerido (puedes desviarte)\n\n{pasos}")
        if (percepcion := estado.get("percepcion")) and percepcion.observaciones:
            secciones.append(
                "## Lo observado hasta ahora\n\n"
                + "\n".join(f"- {o}" for o in percepcion.observaciones)
            )
        if alertas := estado.get("alertas"):
            secciones.append("## Alertas\n\n" + "\n".join(f"- {a}" for a in alertas))
        if ultima:
            secciones.append(
                "## Última ronda\n\nYa no hay herramientas disponibles: responde ahora con "
                "lo que consultaste."
            )
        return "\n\n".join(secciones)

    def _preparar(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        estado: EstadoQA = request.state  # type: ignore[assignment]
        ronda = estado.get("rondas") or _rondas_del_turno(request.messages) + 1
        ultima = ronda >= self._max_rondas
        cambios: dict[str, Any] = {
            "system_message": SystemMessage(content=self.prompt_de_sistema(estado, ultima))
        }
        if ultima:
            cambios["tools"] = []
        return request.override(**cambios)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelCallResult[Any]:
        return handler(self._preparar(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelCallResult[Any]:
        return await handler(self._preparar(request))


# --- Act ---------------------------------------------------------------------------------------


class Accion(AgentMiddleware[EstadoQA, Any]):
    """**Act.** Envuelve cada ejecución de herramienta y deja su registro en el estado.

    El registro (``HerramientaUsada``) sale del artefacto de la herramienta; si la
    llamada falló (argumentos inválidos, herramienta inexistente), se registra el
    error que vio el modelo. Las herramientas son de solo lectura.
    """

    state_schema = EstadoQA

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        return self._registrar(request, handler(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        return self._registrar(request, await handler(request))

    @staticmethod
    def _registrar(
        request: ToolCallRequest, respuesta: ToolMessage | Command[Any]
    ) -> ToolMessage | Command[Any]:
        if not isinstance(respuesta, ToolMessage):
            return respuesta
        llamada = request.tool_call
        if isinstance(respuesta.artifact, HerramientaUsada):
            registro = respuesta.artifact
        else:
            registro = HerramientaUsada(
                nombre=llamada["name"],
                argumentos=dict(llamada["args"]),
                error=texto_de(respuesta) if respuesta.status == "error" else None,
            )
        return Command(update={"messages": [respuesta], "herramientas_usadas": [registro]})
