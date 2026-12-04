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
import re
from typing import Any, Literal
from uuid import UUID

import openai
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, LLMResult
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from qa_stories.config import PRIVATE_PROVIDER, Settings

log = logging.getLogger(__name__)

AgentName = Literal["structurer", "qa"]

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


_REPEATED = re.compile(r"(.+?)\1+")


def single_name(value: str) -> str:
    """``"m/xm/x"`` → ``"m/x"``: in streaming LangChain concatenates the model name of
    every chunk into the merged message's metadata."""
    match = _REPEATED.fullmatch(value)
    return match.group(1) if match else value


class OpenRouterChat(ChatOpenAI):
    """``ChatOpenAI`` that keeps the cost OpenRouter sends in the last streaming chunk.

    LangChain turns that chunk's ``usage`` into token counts and drops ``cost``, so
    in streaming (the QA agent) the cost of a question was unknown (RNF-09). It is
    kept in ``response_metadata["cost_usd"]`` for ``UsageRecorder``.
    """

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict[str, Any],
        default_chunk_class: type,
        base_generation_info: dict[str, Any] | None,
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if generation is None:
            return None
        # Structured output (the planner) streams through beta.chat.completions.stream,
        # which wraps each raw chunk in {"type": "chunk", "chunk": {...}}; LangChain
        # only looks for "usage" at the top level, so tokens and cost were lost there.
        usage = chunk.get("usage") or (chunk.get("chunk") or {}).get("usage") or {}
        message = generation.message
        if usage and isinstance(message, AIMessageChunk) and not message.usage_metadata:
            prompt = int(usage.get("prompt_tokens") or 0)
            completion = int(usage.get("completion_tokens") or 0)
            message.usage_metadata = {
                "input_tokens": prompt,
                "output_tokens": completion,
                "total_tokens": prompt + completion,
            }
        if usage.get("cost") is not None:
            message.response_metadata["cost_usd"] = float(usage["cost"])
        return generation


def record_usage(usage: LlmUsage) -> None:
    log.info("llamada a modelo", extra={"usage": usage.model_dump()})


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
        streamed_cost: float | None = None
        for items in response.generations:
            for generation in items:
                if not isinstance(generation, ChatGeneration):
                    continue
                message = generation.message
                info = generation.generation_info or {}
                model = model or str(
                    info.get("model_name") or message.response_metadata.get("model_name") or ""
                )
                if isinstance(message, AIMessage) and message.usage_metadata:
                    input_tokens += message.usage_metadata["input_tokens"]
                    output_tokens += message.usage_metadata["output_tokens"]
                if (piece := message.response_metadata.get("cost_usd")) is not None:
                    streamed_cost = (streamed_cost or 0.0) + float(piece)
        if not input_tokens and not output_tokens:
            input_tokens = int(raw_usage.get("prompt_tokens") or 0)
            output_tokens = int(raw_usage.get("completion_tokens") or 0)
        cost = raw_usage.get("cost")
        usage = LlmUsage(
            agent=self.agent,
            model=single_name(model) or "desconocido",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=float(cost) if cost is not None else streamed_cost,
        )
        self.usages.append(usage)
        record_usage(usage)


def create_chat_model(config: Settings, agent: AgentName) -> BaseChatModel:
    """Único punto donde se construye el modelo real de un agente.

    Lee ``QA_MODELO_<AGENTE>``, ``QA_TEMPERATURA_<AGENTE>`` y ``QA_MAX_TOKENS_<AGENTE>``.
    """
    model = config.require(f"{agent}_model")
    temperature: float = getattr(config, f"{agent}_temperature")
    max_tokens: int = getattr(config, f"{agent}_max_tokens")
    return OpenRouterChat(
        # Nombres de campo (no los alias ``model``/``api_key``/``base_url``) para mypy.
        model_name=model,
        openai_api_key=SecretStr(config.require("openrouter_api_key")),
        openai_api_base=config.openrouter_url,
        temperature=temperature,
        max_retries=0,
        # Pide el bloque ``usage`` también al final del streaming (RNF-09).
        stream_usage=True,
        # OpenRouter agrega el costo en USD al bloque ``usage``.
        extra_body={
            "usage": {"include": True},
            "max_tokens": max_tokens,
            "provider": PRIVATE_PROVIDER,
        },
        tags=[f"agent:{agent}"],
        metadata={"agent": agent},
    )


def create_model_by_id(config: Settings, model_id: str, max_tokens: int, tag: str) -> BaseChatModel:
    """A chat model chosen at run time: a specialist's pick from the catalog, or the
    vision model of the pipeline. Same OpenRouter settings as ``create_chat_model``.

    The id always comes from the ``.env`` (catalog or ``QA_MODELO_VISION``), checked
    by the caller; never typed in the code (RNF-03).
    """
    return OpenRouterChat(
        model_name=model_id,
        openai_api_key=SecretStr(config.require("openrouter_api_key")),
        openai_api_base=config.openrouter_url,
        temperature=0.0,
        max_retries=0,
        stream_usage=True,
        extra_body={
            "usage": {"include": True},
            "max_tokens": max_tokens,
            "provider": PRIVATE_PROVIDER,
        },
        tags=[f"agent:{tag}"],
        metadata={"agent": tag},
    )
