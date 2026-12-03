"""Modelo de chat falso para pruebas: un ``BaseChatModel`` de LangChain sin red.

Responde lo predefinido, en orden, y guarda lo que recibió. Cada respuesta puede
ser un texto o una lista de llamadas a herramientas (``pedir``). En streaming el
texto llega en trozos de 10 caracteres.

La salida estructurada del planificador (``with_structured_output(QaPlan)``)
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
from pydantic import BaseModel

FAKE_MODEL = "modelo-falso"
PLAN_TOOL_NAME = "QaPlan"
_USO = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}


def pedir(name: str, arguments: dict[str, Any] | None = None, id_: str = "c1") -> ToolCall:
    return ToolCall(name=name, args=arguments or {}, id=id_, type="tool_call")


class Truncated(BaseModel):
    """A scripted text the model leaves unfinished: it ends with ``finish_reason="length"``.

    Not a ``str`` subclass: pydantic would turn it into a plain ``str`` when it
    validates the script, and the mark would be lost.
    """

    text: str

    def __init__(self, text: str) -> None:
        super().__init__(text=text)


class ScriptedModel(BaseChatModel):
    respuestas: list[str | Truncated | list[ToolCall] | BaseException] = []
    plan: dict[str, Any] = {"steps": []}
    llamadas: list[list[BaseMessage]] = []
    herramientas_ofrecidas: list[list[str]] = []
    plans_requested: int = 0

    def __init__(
        self, *respuestas: str | Truncated | list[ToolCall] | BaseException, **kwargs: Any
    ) -> None:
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
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.bind(tools=names, **kwargs)

    # --- Respuestas -------------------------------------------------------------------

    def _next_message(self, messages: list[BaseMessage], tools: list[str]) -> AIMessage:
        if tools == [PLAN_TOOL_NAME]:
            self.plans_requested += 1
            return AIMessage(
                content="",
                tool_calls=[pedir(PLAN_TOOL_NAME, self.plan, "plan")],
                usage_metadata=_USO,  # type: ignore[arg-type]
                response_metadata={"model_name": FAKE_MODEL},
            )
        self.llamadas.append(list(messages))
        self.herramientas_ofrecidas.append(tools)
        reply = self.respuestas.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, list):
            return AIMessage(
                content="",
                tool_calls=reply,
                usage_metadata=_USO,  # type: ignore[arg-type]
                response_metadata={"model_name": FAKE_MODEL},
            )
        metadata: dict[str, Any] = {"model_name": FAKE_MODEL}
        if isinstance(reply, Truncated):
            metadata["finish_reason"] = "length"
            reply = reply.text
        return AIMessage(
            content=reply,
            usage_metadata=_USO,  # type: ignore[arg-type]
            response_metadata=metadata,
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self._next_message(messages, kwargs.get("tools", []))
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"model_name": FAKE_MODEL},
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        message = self._next_message(messages, kwargs.get("tools", []))
        text = message.text
        for i in range(0, len(text), 10):
            piece = ChatGenerationChunk(message=AIMessageChunk(content=text[i : i + 10]))
            if run_manager:
                run_manager.on_llm_new_token(piece.text, chunk=piece)
            yield piece
        # Último trozo: llamadas a herramientas, uso y modelo.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "id": call["id"],
                        "name": call["name"],
                        "args": json.dumps(call["args"]),
                        "index": i,
                        "type": "tool_call_chunk",
                    }
                    for i, call in enumerate(message.tool_calls)
                ],
                usage_metadata=message.usage_metadata,
                response_metadata=message.response_metadata,
            )
        )
