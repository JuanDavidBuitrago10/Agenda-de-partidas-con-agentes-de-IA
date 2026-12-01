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

from qa_historias.agentes.cliente import (
    ERRORES_DEL_PROVEEDOR,
    ConsumoLLM,
    ErrorDelModelo,
    RegistroConsumo,
)
from qa_historias.dominio.modelos import LineaDeTiempo, SalidaEstructurador

NOMBRE_AGENTE = "estructurador"
RUTA_PROMPT = Path(__file__).parent / "prompts" / "estructurador.md"

# Algunos modelos envuelven el JSON en ```json ... ``` aunque se les pida que no.
# Quitar ese envoltorio no cambia el contenido, así que no es "corregir en silencio".
_BLOQUE_DE_CODIGO = re.compile(r"^\s*```(?:json)?\s*\n(.*)\n\s*```\s*$", re.DOTALL)


class RespuestaNoJson(RuntimeError):
    """El modelo no devolvió JSON válido ni después de los reintentos."""


class SalidaCrudaEstructurador(BaseModel):
    """Lo que devuelve el agente: JSON sintácticamente válido, **aún sin validar**."""

    json_texto: str
    intentos: int
    consumo: list[ConsumoLLM]


def cargar_prompt() -> str:
    """Prompt de sistema: instrucciones (``estructurador.md``) + esquema JSON.

    El esquema se genera de ``SalidaEstructurador``: el contrato de la sección 6
    es la única fuente de verdad. Si el contrato cambia, el prompt cambia solo.
    """
    esquema = json.dumps(SalidaEstructurador.model_json_schema(), ensure_ascii=False, indent=2)
    return f"{RUTA_PROMPT.read_text(encoding='utf-8').rstrip()}\n\n```json\n{esquema}\n```\n"


def extraer_json(texto: str) -> str:
    """Devuelve el JSON de la respuesta o lanza ``ValueError`` explicando por qué no lo es."""
    coincidencia = _BLOQUE_DE_CODIGO.match(texto)
    candidato = coincidencia.group(1) if coincidencia else texto.strip()
    json.loads(candidato)  # lanza json.JSONDecodeError (subclase de ValueError)
    return candidato


def _texto(respuesta: BaseMessage) -> str:
    """Contenido de texto de la respuesta (algunos proveedores lo mandan en bloques)."""
    if isinstance(respuesta.content, str):
        return respuesta.content
    return "".join(
        bloque.get("text", "") if isinstance(bloque, dict) else str(bloque)
        for bloque in respuesta.content
    )


@traceable(name="estructurador", run_type="chain", tags=["agente:estructurador"])
def estructurar(
    linea: LineaDeTiempo,
    modelo: BaseChatModel,
    max_intentos: int,
    max_reintentos_llm: int = 0,
) -> SalidaCrudaEstructurador:
    mensajes: list[BaseMessage] = [
        SystemMessage(content=cargar_prompt()),
        HumanMessage(
            content="Línea de tiempo de la reunión:\n\n" + linea.model_dump_json(indent=2)
        ),
    ]
    cadena: Runnable[Any, BaseMessage] = (
        modelo.with_retry(
            retry_if_exception_type=ERRORES_DEL_PROVEEDOR,
            stop_after_attempt=max_reintentos_llm + 1,
        )
        if max_reintentos_llm > 0
        else modelo
    )
    registro = RegistroConsumo(NOMBRE_AGENTE)
    ultimo_error = ""

    for intento in range(1, max_intentos + 1):
        config = RunnableConfig(
            callbacks=[registro],
            run_name=f"{NOMBRE_AGENTE}:intento-{intento}",
            metadata={"intento": intento, "reunion_id": linea.reunion_id},
        )
        try:
            respuesta = cadena.invoke(mensajes, config=config)
        except ERRORES_DEL_PROVEEDOR as error:
            raise ErrorDelModelo(
                f"Falló la llamada al modelo del estructurador: {error}"
            ) from error
        texto = _texto(respuesta)
        if not texto.strip():
            raise ErrorDelModelo("El modelo del estructurador devolvió una respuesta vacía")
        try:
            return SalidaCrudaEstructurador(
                json_texto=extraer_json(texto), intentos=intento, consumo=registro.consumos
            )
        except ValueError as error:
            ultimo_error = str(error)
            mensajes += [
                AIMessage(content=texto),
                HumanMessage(
                    content=(
                        f"Tu respuesta no es JSON válido ({ultimo_error}). Responde de nuevo "
                        "solo con el objeto JSON, sin texto adicional."
                    )
                ),
            ]

    raise RespuestaNoJson(
        f"El estructurador no devolvió JSON válido después de {max_intentos} intentos. "
        f"Último error: {ultimo_error}"
    )
