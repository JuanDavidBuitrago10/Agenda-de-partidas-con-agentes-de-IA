"""Modelos de chat de LangChain apuntando a OpenRouter, y registro de consumo.

Decisiones:

- **Los agentes dependen de ``BaseChatModel``** (la interfaz de LangChain), no
  del SDK de un proveedor. Este es el único módulo que sabe que detrás hay
  OpenRouter. Las pruebas usan ``tests/unit/clientes_falsos.py: ModeloGuionado``.
- **OpenRouter con ``ChatOpenAI``**: OpenRouter expone una API compatible con la
  de OpenAI, así que basta con cambiar ``base_url``. El modelo concreto sale de la
  configuración, nunca del código (RNF-03).
- **``max_tokens`` va en ``extra_body``**: ``ChatOpenAI`` lo renombra a
  ``max_completion_tokens``, que no todos los proveedores detrás de OpenRouter
  aceptan. Por ``extra_body`` llega tal cual.
- **Sin reintentos en el cliente** (``max_retries=0``): los reintentos ante fallos
  transitorios los decide el código de cada agente (``QA_MAX_REINTENTOS_LLM``),
  así quedan visibles en las trazas y no se multiplican.
- **Consumo por llamada (RNF-09)**: ``RegistroConsumo`` es un *callback* que se
  pasa **por invocación** (no se fija en el modelo, que puede ser compartido entre
  peticiones). Registra una línea de log por llamada, y el ``reunion_id`` lo pone
  el contexto de logs. El costo en USD solo llega cuando OpenRouter lo informa
  (en streaming LangChain no lo conserva).
- **Trazas (LangSmith)**: cada modelo lleva ``tags``/``metadata`` con el agente.
"""

import logging
from typing import Any, Literal
from uuid import UUID

import openai
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from qa_stories.config import Configuracion

log = logging.getLogger(__name__)

AgentName = Literal["estructurador", "qa"]

# Errores del proveedor que se traducen a ``ErrorDelModelo``. Un error de
# programación (TypeError, KeyError…) no entra aquí: debe verse como tal.
PROVIDER_ERRORS: tuple[type[BaseException], ...] = (openai.OpenAIError,)


class LlmUsage(BaseModel):
    """Lo que costó una llamada. ``costo_usd`` solo si el proveedor lo informa."""

    agent: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None = None


class ModelError(RuntimeError):
    """El proveedor respondió con un error o con una respuesta vacía."""


def record_usage(usage: LlmUsage) -> None:
    log.info("llamada a modelo", extra={"consumo": usage.model_dump()})


class UsageRecorder(BaseCallbackHandler):
    """Acumula y registra el consumo de cada llamada a un modelo de chat."""

    def __init__(self, agent: str) -> None:
        self.agent = agent
        self.usages: list[LlmUsage] = []

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        output = response.llm_output or {}
        raw_usage: dict[str, Any] = output.get("token_usage") or {}
        model = str(output.get("model_name") or "")
        input_tokens = output_tokens = 0
        for items in response.generations:
            for generation in items:
                if not isinstance(generation, ChatGeneration):
                    continue
                mensaje = generation.message
                info = generation.generation_info or {}
                model = model or str(
                    info.get("model_name") or mensaje.response_metadata.get("model_name") or ""
                )
                if isinstance(mensaje, AIMessage) and mensaje.usage_metadata:
                    input_tokens += mensaje.usage_metadata["input_tokens"]
                    output_tokens += mensaje.usage_metadata["output_tokens"]
        if not input_tokens and not output_tokens:
            input_tokens = int(raw_usage.get("prompt_tokens") or 0)
            output_tokens = int(raw_usage.get("completion_tokens") or 0)
        costo = raw_usage.get("cost")
        usage = LlmUsage(
            agent=self.agent,
            model=model or "desconocido",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=float(costo) if costo is not None else None,
        )
        self.usages.append(usage)
        record_usage(usage)


def create_chat_model(config: Configuracion, agent: AgentName) -> BaseChatModel:
    """Único punto donde se construye el modelo real de un agente.

    Lee ``QA_MODELO_<AGENTE>``, ``QA_TEMPERATURA_<AGENTE>`` y ``QA_MAX_TOKENS_<AGENTE>``.
    """
    model = config.requerir(f"modelo_{agent}")
    temperature: float = getattr(config, f"temperatura_{agent}")
    max_tokens: int = getattr(config, f"max_tokens_{agent}")
    return ChatOpenAI(
        # Nombres de campo (no los alias ``model``/``api_key``/``base_url``) para mypy.
        model_name=model,
        openai_api_key=SecretStr(config.requerir("openrouter_api_key")),
        openai_api_base=config.openrouter_url,
        temperature=temperature,
        max_retries=0,
        # Pide el bloque ``usage`` también al final del streaming (RNF-09).
        stream_usage=True,
        # OpenRouter agrega el costo en USD al bloque ``usage``.
        extra_body={"usage": {"include": True}, "max_tokens": max_tokens},
        tags=[f"agente:{agent}"],
        metadata={"agente": agent},
    )
