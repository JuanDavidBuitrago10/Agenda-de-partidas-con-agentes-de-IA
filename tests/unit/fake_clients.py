"""Modelo de chat falso para pruebas: un ``BaseChatModel`` de LangChain sin red.

Responde lo predefinido, en orden, y guarda lo que recibió. Cada respuesta puede
ser un texto o una lista de llamadas a herramientas (``pedir``). En streaming el
texto llega en trozos de 10 caracteres.

La salida estructurada del planificador (``with_structured_output(PlanQA)``)
**no consume el guion**: responde siempre ``plan`` (por defecto, sin pasos). Así
cada prueba del agente de QA guiona solo las rondas del razonamiento.
"""

import json
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolCall
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

MODELO_FALSO = "modelo-falso"
NOMBRE_PLAN = "PlanQA"
_USO = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}


def pedir(nombre: str, argumentos: dict[str, Any] | None = None, id_: str = "c1") -> ToolCall:
    return ToolCall(name=nombre, args=argumentos or {}, id=id_, type="tool_call")


class ModeloGuionado(BaseChatModel):
    respuestas: list[str | list[ToolCall] | BaseException] = []
    plan: dict[str, Any] = {"pasos": []}
    llamadas: list[list[BaseMessage]] = []
    herramientas_ofrecidas: list[list[str]] = []
    planes_pedidos: int = 0

    def __init__(self, *respuestas: str | list[ToolCall] | BaseException, **kwargs: Any) -> None:
        super().__init__(respuestas=list(respuestas), **kwargs)
        # Listas propias por instancia (los valores por defecto de pydantic se copian,
        # pero se reasignan para que quede explícito).
        self.llamadas = []
        self.herramientas_ofrecidas = []

    @property
    def _llm_type(self) -> str:
        return "guionado"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | BaseTool | Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        nombres = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.bind(herramientas=nombres, **kwargs)

    # --- Respuestas -------------------------------------------------------------------

    def _siguiente(self, mensajes: list[BaseMessage], herramientas: list[str]) -> AIMessage:
        if herramientas == [NOMBRE_PLAN]:
            self.planes_pedidos += 1
            return AIMessage(
                content="",
                tool_calls=[pedir(NOMBRE_PLAN, self.plan, "plan")],
                usage_metadata=_USO,  # type: ignore[arg-type]
                response_metadata={"model_name": MODELO_FALSO},
            )
        self.llamadas.append(list(mensajes))
        self.herramientas_ofrecidas.append(herramientas)
        respuesta = self.respuestas.pop(0)
        if isinstance(respuesta, BaseException):
            raise respuesta
        if isinstance(respuesta, list):
            return AIMessage(
                content="",
                tool_calls=respuesta,
                usage_metadata=_USO,  # type: ignore[arg-type]
                response_metadata={"model_name": MODELO_FALSO},
            )
        return AIMessage(
            content=respuesta,
            usage_metadata=_USO,  # type: ignore[arg-type]
            response_metadata={"model_name": MODELO_FALSO},
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        mensaje = self._siguiente(messages, kwargs.get("herramientas", []))
        return ChatResult(
            generations=[ChatGeneration(message=mensaje)],
            llm_output={"model_name": MODELO_FALSO},
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        mensaje = self._siguiente(messages, kwargs.get("herramientas", []))
        texto = mensaje.text
        for i in range(0, len(texto), 10):
            trozo = ChatGenerationChunk(message=AIMessageChunk(content=texto[i : i + 10]))
            if run_manager:
                run_manager.on_llm_new_token(trozo.text, chunk=trozo)
            yield trozo
        # Último trozo: llamadas a herramientas, uso y modelo.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "id": llamada["id"],
                        "name": llamada["name"],
                        "args": json.dumps(llamada["args"]),
                        "index": i,
                        "type": "tool_call_chunk",
                    }
                    for i, llamada in enumerate(mensaje.tool_calls)
                ],
                usage_metadata=mensaje.usage_metadata,
                response_metadata={"model_name": MODELO_FALSO},
            )
        )
