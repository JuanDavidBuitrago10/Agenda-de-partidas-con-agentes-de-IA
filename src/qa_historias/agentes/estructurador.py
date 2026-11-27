"""Agente 1: estructurador (RF-07).

Recibe la ``LineaDeTiempo`` de una reunión y devuelve, como texto JSON, las
historias de usuario y los tramos sin asignar.

Frontera agente / código, en concreto:

- **El agente decide**: qué historia se discute en cada tramo, qué es un caso
  de prueba, cuánta confianza tiene.
- **El código ejecuta y verifica**: este módulo solo arma la conversación y
  comprueba que la respuesta sea JSON. Las reglas de negocio (RF-08) viven en
  ``dominio/validacion.py``, y guardar es trabajo de la persistencia. El agente
  no tiene herramientas: no lee ni escribe nada por su cuenta.

Reintento (RF-08): si la respuesta no es JSON, se pide una corrección **una
vez**, mostrando al modelo el error. Si vuelve a fallar, se lanza
``RespuestaNoJson`` con un mensaje claro. El reintento es una regla fija del
código, no una decisión del modelo.
"""

import json
import re
from pathlib import Path

from pydantic import BaseModel

from qa_historias.agentes.cliente import ClienteLLM, ConsumoLLM, Mensaje
from qa_historias.dominio.modelos import LineaDeTiempo, SalidaEstructurador

NOMBRE_AGENTE = "estructurador"
RUTA_PROMPT = Path(__file__).parent / "prompts" / "estructurador.md"
INTENTOS_MAXIMOS = 2  # el primero + un reintento

# Algunos modelos envuelven el JSON en ```json ... ``` aunque se les pida que no.
# Quitar ese envoltorio no cambia el contenido, así que no es "corregir en silencio".
_BLOQUE_DE_CODIGO = re.compile(r"^\s*```(?:json)?\s*\n(.*)\n\s*```\s*$", re.DOTALL)


class RespuestaNoJson(RuntimeError):
    """El modelo no devolvió JSON válido ni después del reintento."""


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


def estructurar(
    linea: LineaDeTiempo,
    cliente: ClienteLLM,
    modelo: str,
    temperatura: float,
    max_tokens: int,
) -> SalidaCrudaEstructurador:
    mensajes = [
        Mensaje(rol="system", contenido=cargar_prompt()),
        Mensaje(
            rol="user",
            contenido="Línea de tiempo de la reunión:\n\n" + linea.model_dump_json(indent=2),
        ),
    ]
    consumo: list[ConsumoLLM] = []
    ultimo_error = ""

    for intento in range(1, INTENTOS_MAXIMOS + 1):
        respuesta = cliente.completar(NOMBRE_AGENTE, mensajes, modelo, temperatura, max_tokens)
        consumo.append(respuesta.consumo)
        try:
            return SalidaCrudaEstructurador(
                json_texto=extraer_json(respuesta.texto), intentos=intento, consumo=consumo
            )
        except ValueError as error:
            ultimo_error = str(error)
            mensajes += [
                Mensaje(rol="assistant", contenido=respuesta.texto),
                Mensaje(
                    rol="user",
                    contenido=(
                        f"Tu respuesta no es JSON válido ({ultimo_error}). Responde de nuevo "
                        "solo con el objeto JSON, sin texto adicional."
                    ),
                ),
            ]

    raise RespuestaNoJson(
        f"El estructurador no devolvió JSON válido después de {INTENTOS_MAXIMOS} intentos. "
        f"Último error: {ultimo_error}"
    )
