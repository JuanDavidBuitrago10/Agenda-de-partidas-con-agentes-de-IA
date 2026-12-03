"""Agente 1: estructurador (RF-07).

Recibe la ``LineaDeTiempo`` de una reunión y devuelve, como texto JSON, las
historias de usuario y los tramos sin asignar.

**No es un agente con bucle ni herramientas**: hace una sola tarea con una
llamada al modelo. Por eso es una cadena simple de LangChain y no un grafo; el
único que necesita ser agéntico es el de QA.

Frontera agente / código, en concreto:

- **El modelo decide**: qué historia se discute en cada tramo, qué es un caso
  de prueba, cuánta confianza tiene.
- **El código ejecuta y verifica**: este módulo solo arma la conversación y
  comprueba que la respuesta sea JSON. Las reglas de negocio (RF-08) viven en
  ``dominio/validacion.py``, y guardar es trabajo de la persistencia.

Dos clases de reintento, ambas reglas fijas del código:

- **JSON inválido (RF-08)**: se le muestra el error al modelo y se pide una
  corrección, hasta ``QA_MAX_INTENTOS_ESTRUCTURADOR`` intentos en total. Si
  sigue fallando, ``RespuestaNoJson`` con un mensaje claro.
- **Fallo transitorio del proveedor**: ``with_retry`` con espera exponencial,
  hasta ``QA_MAX_REINTENTOS_LLM`` reintentos. Si se agotan, ``ErrorDelModelo``.

Toda la estructuración queda como **una sola traza** en LangSmith
(``@traceable``), con los intentos anidados.
"""

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langsmith import traceable
from pydantic import BaseModel

from qa_stories.agents.client import (
    PROVIDER_ERRORS,
    LlmUsage,
    ModelError,
    UsageRecorder,
)
from qa_stories.domain.models import KnownStory, StructurerOutput, Timeline

AGENT_NAME = "structurer"
PROMPT_PATH = Path(__file__).parent / "prompts" / "structurer.md"

# Algunos modelos envuelven el JSON en ```json ... ``` aunque se les pida que no.
# Quitar ese envoltorio no cambia el contenido, así que no es "corregir en silencio".
_CODE_BLOCK = re.compile(r"^\s*```(?:json)?\s*\n(.*)\n\s*```\s*$", re.DOTALL)


class NonJsonResponse(RuntimeError):
    """El modelo no devolvió JSON válido ni después de los reintentos."""


class RawStructurerOutput(BaseModel):
    """Lo que devuelve el agente: JSON sintácticamente válido, **aún sin validar**."""

    json_text: str
    attempts: int
    usage: list[LlmUsage]


def load_prompt() -> str:
    """Prompt de sistema: instrucciones (``structurer.md``) + esquema JSON.

    El esquema se genera de ``SalidaEstructurador``: el contrato de la sección 6
    es la única fuente de verdad. Si el contrato cambia, el prompt cambia solo.
    """
    schema = json.dumps(StructurerOutput.model_json_schema(), ensure_ascii=False, indent=2)
    return f"{PROMPT_PATH.read_text(encoding='utf-8').rstrip()}\n\n```json\n{schema}\n```\n"


def extract_json(text: str) -> str:
    """Devuelve el JSON de la respuesta o lanza ``ValueError`` explicando por qué no lo es."""
    found_match = _CODE_BLOCK.match(text)
    candidate = found_match.group(1) if found_match else text.strip()
    json.loads(candidate)  # lanza json.JSONDecodeError (subclase de ValueError)
    return candidate


def _text(reply: BaseMessage) -> str:
    """Contenido de texto de la respuesta (algunos proveedores lo mandan en bloques)."""
    if isinstance(reply.content, str):
        return reply.content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block) for block in reply.content
    )


@traceable(name="structurer", run_type="chain", tags=["agent:structurer"])
def structure(
    timeline: Timeline,
    model: BaseChatModel,
    max_attempts: int,
    max_llm_retries: int = 0,
    known_stories: list[KnownStory] | None = None,
) -> RawStructurerOutput:
    catalog = json.dumps(
        [s.model_dump() for s in known_stories or []], ensure_ascii=False, indent=2
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=load_prompt()),
        HumanMessage(
            content="Línea de tiempo de la reunión:\n\n"
            + timeline.model_dump_json(indent=2)
            + "\n\nCatálogo de historias conocidas (puede estar vacío):\n\n"
            + catalog
        ),
    ]
    chain: Runnable[Any, BaseMessage] = (
        model.with_retry(
            retry_if_exception_type=PROVIDER_ERRORS,
            stop_after_attempt=max_llm_retries + 1,
        )
        if max_llm_retries > 0
        else model
    )
    record = UsageRecorder(AGENT_NAME)
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        config = RunnableConfig(
            callbacks=[record],
            run_name=f"{AGENT_NAME}:intento-{attempt}",
            metadata={"intento": attempt, "reunion_id": timeline.meeting_id},
        )
        try:
            reply = chain.invoke(messages, config=config)
        except PROVIDER_ERRORS as error:
            raise ModelError(f"Falló la llamada al modelo del estructurador: {error}") from error
        text = _text(reply)
        if not text.strip():
            raise ModelError("El modelo del estructurador devolvió una respuesta vacía")
        try:
            return RawStructurerOutput(
                json_text=extract_json(text), attempts=attempt, usage=record.usages
            )
        except ValueError as error:
            last_error = str(error)
            messages += [
                AIMessage(content=text),
                HumanMessage(
                    content=(
                        f"Tu respuesta no es JSON válido ({last_error}). Responde de nuevo "
                        "solo con el objeto JSON, sin texto adicional."
                    )
                ),
            ]

    raise NonJsonResponse(
        f"El estructurador no devolvió JSON válido después de {max_attempts} intentos. "
        f"Último error: {last_error}"
    )
