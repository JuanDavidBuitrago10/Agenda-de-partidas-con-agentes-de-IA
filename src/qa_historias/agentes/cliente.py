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
- **Dos formas de llamar**:
  ``completar`` (una respuesta de texto; la usa el estructurador) y
  ``conversar`` (con herramientas y en streaming; la usa el agente de QA). El
  cliente solo transporta: **no ejecuta herramientas**. Devuelve las que el
  modelo pidió y el agente decide qué hacer con ellas.
"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, Literal

from openai import OpenAI
from pydantic import BaseModel

log = logging.getLogger(__name__)


class LlamadaPedida(BaseModel):
    """Una herramienta que el modelo pidió ejecutar. ``argumentos`` es JSON en texto."""

    id: str
    nombre: str
    argumentos: str


class Mensaje(BaseModel):
    rol: Literal["system", "user", "assistant", "tool"]
    contenido: str = ""
    # Solo en mensajes ``assistant`` que piden herramientas.
    llamadas: list[LlamadaPedida] = []
    # Solo en mensajes ``tool``: a qué llamada responde.
    id_llamada: str | None = None


class DefinicionHerramienta(BaseModel):
    nombre: str
    descripcion: str
    parametros: dict[str, Any]  # JSON Schema de los argumentos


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


class TextoParcial(BaseModel):
    """Un trozo de texto que llegó en streaming."""

    texto: str


class RespuestaModelo(BaseModel):
    """Fin de una llamada en streaming: texto completo y herramientas pedidas."""

    texto: str
    llamadas: list[LlamadaPedida]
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

    @abstractmethod
    def conversar(
        self,
        agente: str,
        mensajes: list[Mensaje],
        herramientas: list[DefinicionHerramienta],
        modelo: str,
        temperatura: float,
        max_tokens: int,
    ) -> Iterator[TextoParcial | RespuestaModelo]:
        """Emite ``TextoParcial`` a medida que llega y termina con un ``RespuestaModelo``."""


def registrar_consumo(consumo: ConsumoLLM) -> None:
    log.info("llamada a modelo", extra={"consumo": consumo.model_dump()})


def _a_openai(mensaje: Mensaje) -> dict[str, Any]:
    if mensaje.rol == "tool":
        return {"role": "tool", "tool_call_id": mensaje.id_llamada, "content": mensaje.contenido}
    if mensaje.rol == "assistant" and mensaje.llamadas:
        return {
            "role": "assistant",
            "content": mensaje.contenido or None,
            "tool_calls": [
                {
                    "id": llamada.id,
                    "type": "function",
                    "function": {"name": llamada.nombre, "arguments": llamada.argumentos},
                }
                for llamada in mensaje.llamadas
            ],
        }
    return {"role": mensaje.rol, "content": mensaje.contenido}


def _consumo(agente: str, modelo: str, uso: Any) -> ConsumoLLM:
    return ConsumoLLM(
        agente=agente,
        modelo=modelo,
        tokens_entrada=getattr(uso, "prompt_tokens", 0) or 0,
        tokens_salida=getattr(uso, "completion_tokens", 0) or 0,
        costo_usd=getattr(uso, "cost", None),
    )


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
                messages=[_a_openai(m) for m in mensajes],
                temperature=temperatura,
                max_tokens=max_tokens,
                # OpenRouter agrega el costo en USD al bloque ``usage``.
                extra_body={"usage": {"include": True}},
            )
        except Exception as error:  # el SDK tiene muchas excepciones; todas son "falló el modelo"
            raise ErrorDelModelo(f"Falló la llamada al modelo {modelo}: {error}") from error

        if not respuesta.choices or respuesta.choices[0].message.content is None:
            raise ErrorDelModelo(f"El modelo {modelo} devolvió una respuesta vacía")

        consumo = _consumo(agente, getattr(respuesta, "model", None) or modelo, respuesta.usage)
        registrar_consumo(consumo)
        return RespuestaLLM(texto=respuesta.choices[0].message.content, consumo=consumo)

    def conversar(
        self,
        agente: str,
        mensajes: list[Mensaje],
        herramientas: list[DefinicionHerramienta],
        modelo: str,
        temperatura: float,
        max_tokens: int,
    ) -> Iterator[TextoParcial | RespuestaModelo]:
        try:
            parametros: dict[str, Any] = {
                "model": modelo,
                "messages": [_a_openai(m) for m in mensajes],
                "temperature": temperatura,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                "extra_body": {"usage": {"include": True}},
            }
            # La API rechaza ``tools: []``: sin herramientas, el parámetro se omite.
            if herramientas:
                parametros["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": h.nombre,
                            "description": h.descripcion,
                            "parameters": h.parametros,
                        },
                    }
                    for h in herramientas
                ]
            flujo = self._sdk.chat.completions.create(**parametros)
            texto: list[str] = []
            # Las llamadas a herramientas llegan troceadas; se arman por su índice.
            partes: dict[int, dict[str, str]] = {}
            uso: Any = None
            modelo_real = modelo
            for trozo in flujo:
                modelo_real = getattr(trozo, "model", None) or modelo_real
                if getattr(trozo, "usage", None) is not None:
                    uso = trozo.usage
                if not trozo.choices:
                    continue
                delta = trozo.choices[0].delta
                if getattr(delta, "content", None):
                    texto.append(delta.content)
                    yield TextoParcial(texto=delta.content)
                for parcial in getattr(delta, "tool_calls", None) or []:
                    actual = partes.setdefault(
                        parcial.index, {"id": "", "nombre": "", "argumentos": ""}
                    )
                    if parcial.id:
                        actual["id"] = parcial.id
                    if parcial.function is not None:
                        actual["nombre"] += parcial.function.name or ""
                        actual["argumentos"] += parcial.function.arguments or ""
        except ErrorDelModelo:
            raise
        except Exception as error:
            raise ErrorDelModelo(f"Falló la llamada al modelo {modelo}: {error}") from error

        consumo = _consumo(agente, modelo_real, uso)
        registrar_consumo(consumo)
        yield RespuestaModelo(
            texto="".join(texto),
            llamadas=[
                LlamadaPedida(id=p["id"], nombre=p["nombre"], argumentos=p["argumentos"] or "{}")
                for _, p in sorted(partes.items())
            ],
            consumo=consumo,
        )
