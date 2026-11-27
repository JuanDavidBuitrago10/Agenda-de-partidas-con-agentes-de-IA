"""Agente 2: QA (RF-10).

Responde preguntas sobre las historias consultando la base **solo con
herramientas de lectura**. Frontera agente / código:

- **El modelo decide** qué herramientas usar, con qué argumentos y qué responder.
- **El código ejecuta**: corre las herramientas pedidas (``herramientas_qa``),
  le devuelve los resultados y pone un tope de rondas. No hay orquestador: el
  ciclo "modelo → herramientas → modelo" es un ``for`` fijo.
- **El agente no escribe nada.** Emite eventos; quien lo llama (API o CLI)
  decide qué guardar. Guardar la conversación es trabajo de la API.

Eventos emitidos (sirven para el streaming de ``POST /chat``):

- ``EventoTexto``: un trozo de la respuesta, a medida que el modelo la escribe.
- ``EventoHerramienta``: una herramienta que se acaba de ejecutar.
- ``EventoFin``: la respuesta completa, las herramientas usadas y el consumo.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from qa_historias.agentes.cliente import (
    ClienteLLM,
    ConsumoLLM,
    Mensaje,
    RespuestaModelo,
    TextoParcial,
)
from qa_historias.agentes.herramientas_qa import EjecutorHerramientas
from qa_historias.persistencia.repositorios import HerramientaUsada, MensajeConversacion

NOMBRE_AGENTE = "qa"
RUTA_PROMPT = Path(__file__).parent / "prompts" / "qa.md"


class EventoTexto(BaseModel):
    tipo: Literal["texto"] = "texto"
    texto: str


class EventoHerramienta(BaseModel):
    tipo: Literal["herramienta"] = "herramienta"
    herramienta: HerramientaUsada


class EventoFin(BaseModel):
    tipo: Literal["fin"] = "fin"
    texto: str
    herramientas: list[HerramientaUsada]
    consumo: list[ConsumoLLM]
    rondas: int


EventoAgente = EventoTexto | EventoHerramienta | EventoFin


def cargar_prompt() -> str:
    return RUTA_PROMPT.read_text(encoding="utf-8")


def _historial(previos: list[MensajeConversacion]) -> list[Mensaje]:
    """Solo el texto de los turnos anteriores; los resultados de herramientas de
    turnos pasados no se reenvían (el agente puede volver a consultar)."""
    return [
        Mensaje(rol="user" if m.rol == "usuario" else "assistant", contenido=m.texto)
        for m in previos
    ]


def responder(
    pregunta: str,
    previos: list[MensajeConversacion],
    cliente: ClienteLLM,
    herramientas: EjecutorHerramientas,
    modelo: str,
    temperatura: float,
    max_tokens: int,
    max_rondas: int,
) -> Iterator[EventoAgente]:
    mensajes = [
        Mensaje(rol="system", contenido=cargar_prompt()),
        *_historial(previos),
        Mensaje(rol="user", contenido=pregunta),
    ]
    usadas: list[HerramientaUsada] = []
    consumo: list[ConsumoLLM] = []
    texto_total: list[str] = []

    for ronda in range(1, max_rondas + 1):
        # En la última ronda no se ofrecen herramientas: el modelo debe responder
        # con lo que ya tiene. Así el ciclo siempre termina.
        ultima = ronda == max_rondas
        respuesta: RespuestaModelo | None = None
        for evento in cliente.conversar(
            NOMBRE_AGENTE,
            mensajes,
            [] if ultima else herramientas.definiciones,
            modelo,
            temperatura,
            max_tokens,
        ):
            if isinstance(evento, TextoParcial):
                texto_total.append(evento.texto)
                yield EventoTexto(texto=evento.texto)
            else:
                respuesta = evento
        assert respuesta is not None, "conversar() siempre termina con un RespuestaModelo"
        consumo.append(respuesta.consumo)

        if not respuesta.llamadas:
            yield EventoFin(
                texto="".join(texto_total),
                herramientas=usadas,
                consumo=consumo,
                rondas=ronda,
            )
            return

        # El modelo pidió herramientas: el código las ejecuta y le devuelve los resultados.
        mensajes.append(
            Mensaje(rol="assistant", contenido=respuesta.texto, llamadas=respuesta.llamadas)
        )
        if respuesta.texto:
            texto_total.append("\n\n")
        for llamada in respuesta.llamadas:
            resultado = herramientas.ejecutar(llamada.nombre, llamada.argumentos)
            usadas.append(resultado.registro)
            yield EventoHerramienta(herramienta=resultado.registro)
            mensajes.append(
                Mensaje(rol="tool", contenido=resultado.para_el_modelo, id_llamada=llamada.id)
            )

    # Inalcanzable: la última ronda no ofrece herramientas, así que no puede pedir más.
    raise AssertionError("el ciclo del agente terminó sin respuesta")
