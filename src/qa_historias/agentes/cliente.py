"""Envoltorio del SDK del modelo de lenguaje.

Decisiones:

- **Interfaz propia (``ClienteLLM``)**: los agentes dependen de "algo que
  completa mensajes", no del SDK. Las pruebas usan un cliente falso y cambiar de
  proveedor solo cambia este archivo.
- **OpenRouter con el SDK oficial de OpenAI**: OpenRouter expone una API
  compatible, así que basta con cambiar ``base_url``. El modelo concreto (por
  ejemplo un Claude) sale de la configuración, nunca del código (RNF-03).
- **Cada llamada registra su consumo (RNF-09)**: una línea de log con modelo,
  tokens y costo. El ``reunion_id`` lo agrega el contexto de logs, así que el
  costo queda atribuido a la reunión sin pasarlo como argumento.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Literal

from openai import OpenAI
from pydantic import BaseModel

log = logging.getLogger(__name__)


class Mensaje(BaseModel):
    rol: Literal["system", "user", "assistant"]
    contenido: str


class ConsumoLLM(BaseModel):
    """Lo que costó una llamada. ``costo_usd`` solo si el proveedor lo informa."""

    agente: str
    modelo: str
    tokens_entrada: int
    tokens_salida: int
    costo_usd: float | None = None


class RespuestaLLM(BaseModel):
    texto: str
    consumo: ConsumoLLM


class ErrorDelModelo(RuntimeError):
    """El proveedor respondió con un error o con una respuesta vacía."""


class ClienteLLM(ABC):
    @abstractmethod
    def completar(
        self,
        agente: str,
        mensajes: list[Mensaje],
        modelo: str,
        temperatura: float,
        max_tokens: int,
    ) -> RespuestaLLM:
        """Envía la conversación y devuelve el texto de la respuesta.

        ``agente`` solo sirve para atribuir el consumo en los logs.
        """


def registrar_consumo(consumo: ConsumoLLM) -> None:
    log.info("llamada a modelo", extra={"consumo": consumo.model_dump()})


class ClienteOpenRouter(ClienteLLM):
    def __init__(self, api_key: str, url: str, sdk: Any = None) -> None:
        # ``sdk`` permite inyectar un doble en las pruebas sin tocar la red.
        # Se tipa como Any: los mensajes se arman a partir de ``Mensaje`` (ya validado)
        # y los TypedDict del SDK no aportan seguridad extra aquí.
        self._sdk: Any = sdk if sdk is not None else OpenAI(api_key=api_key, base_url=url)

    def completar(
        self,
        agente: str,
        mensajes: list[Mensaje],
        modelo: str,
        temperatura: float,
        max_tokens: int,
    ) -> RespuestaLLM:
        try:
            respuesta = self._sdk.chat.completions.create(
                model=modelo,
                messages=[{"role": m.rol, "content": m.contenido} for m in mensajes],
                temperature=temperatura,
                max_tokens=max_tokens,
                # OpenRouter agrega el costo en USD al bloque ``usage``.
                extra_body={"usage": {"include": True}},
            )
        except Exception as error:  # el SDK tiene muchas excepciones; todas son "falló el modelo"
            raise ErrorDelModelo(f"Falló la llamada al modelo {modelo}: {error}") from error

        if not respuesta.choices or respuesta.choices[0].message.content is None:
            raise ErrorDelModelo(f"El modelo {modelo} devolvió una respuesta vacía")

        uso = respuesta.usage
        consumo = ConsumoLLM(
            agente=agente,
            modelo=getattr(respuesta, "model", None) or modelo,
            tokens_entrada=getattr(uso, "prompt_tokens", 0) or 0,
            tokens_salida=getattr(uso, "completion_tokens", 0) or 0,
            costo_usd=getattr(uso, "cost", None),
        )
        registrar_consumo(consumo)
        return RespuestaLLM(texto=respuesta.choices[0].message.content, consumo=consumo)
