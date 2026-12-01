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

from qa_historias.config import Configuracion

log = logging.getLogger(__name__)

NombreAgente = Literal["estructurador", "qa"]

# Errores del proveedor que se traducen a ``ErrorDelModelo``. Un error de
# programación (TypeError, KeyError…) no entra aquí: debe verse como tal.
ERRORES_DEL_PROVEEDOR: tuple[type[BaseException], ...] = (openai.OpenAIError,)


class ConsumoLLM(BaseModel):
    """Lo que costó una llamada. ``costo_usd`` solo si el proveedor lo informa."""

    agente: str
    modelo: str
    tokens_entrada: int
    tokens_salida: int
    costo_usd: float | None = None


class ErrorDelModelo(RuntimeError):
    """El proveedor respondió con un error o con una respuesta vacía."""


def registrar_consumo(consumo: ConsumoLLM) -> None:
    log.info("llamada a modelo", extra={"consumo": consumo.model_dump()})


class RegistroConsumo(BaseCallbackHandler):
    """Acumula y registra el consumo de cada llamada a un modelo de chat."""

    def __init__(self, agente: str) -> None:
        self.agente = agente
        self.consumos: list[ConsumoLLM] = []

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        salida = response.llm_output or {}
        uso_crudo: dict[str, Any] = salida.get("token_usage") or {}
        modelo = str(salida.get("model_name") or "")
        tokens_entrada = tokens_salida = 0
        for lista in response.generations:
            for generacion in lista:
                if not isinstance(generacion, ChatGeneration):
                    continue
                mensaje = generacion.message
                info = generacion.generation_info or {}
                modelo = modelo or str(
                    info.get("model_name") or mensaje.response_metadata.get("model_name") or ""
                )
                if isinstance(mensaje, AIMessage) and mensaje.usage_metadata:
                    tokens_entrada += mensaje.usage_metadata["input_tokens"]
                    tokens_salida += mensaje.usage_metadata["output_tokens"]
        if not tokens_entrada and not tokens_salida:
            tokens_entrada = int(uso_crudo.get("prompt_tokens") or 0)
            tokens_salida = int(uso_crudo.get("completion_tokens") or 0)
        costo = uso_crudo.get("cost")
        consumo = ConsumoLLM(
            agente=self.agente,
            modelo=modelo or "desconocido",
            tokens_entrada=tokens_entrada,
            tokens_salida=tokens_salida,
            costo_usd=float(costo) if costo is not None else None,
        )
        self.consumos.append(consumo)
        registrar_consumo(consumo)


def crear_modelo_chat(config: Configuracion, agente: NombreAgente) -> BaseChatModel:
    """Único punto donde se construye el modelo real de un agente.

    Lee ``QA_MODELO_<AGENTE>``, ``QA_TEMPERATURA_<AGENTE>`` y ``QA_MAX_TOKENS_<AGENTE>``.
    """
    modelo = config.requerir(f"modelo_{agente}")
    temperatura: float = getattr(config, f"temperatura_{agente}")
    max_tokens: int = getattr(config, f"max_tokens_{agente}")
    return ChatOpenAI(
        # Nombres de campo (no los alias ``model``/``api_key``/``base_url``) para mypy.
        model_name=modelo,
        openai_api_key=SecretStr(config.requerir("openrouter_api_key")),
        openai_api_base=config.openrouter_url,
        temperature=temperatura,
        max_retries=0,
        # Pide el bloque ``usage`` también al final del streaming (RNF-09).
        stream_usage=True,
        # OpenRouter agrega el costo en USD al bloque ``usage``.
        extra_body={"usage": {"include": True}, "max_tokens": max_tokens},
        tags=[f"agente:{agente}"],
        metadata={"agente": agente},
    )
