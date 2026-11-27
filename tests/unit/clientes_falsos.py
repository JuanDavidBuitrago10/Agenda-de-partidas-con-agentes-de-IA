"""Clientes de modelo falsos para pruebas: responden lo predefinido, sin red."""

from collections.abc import Iterator

from qa_historias.agentes.cliente import (
    ClienteLLM,
    ConsumoLLM,
    DefinicionHerramienta,
    LlamadaPedida,
    Mensaje,
    RespuestaLLM,
    RespuestaModelo,
    TextoParcial,
)


def _consumo(agente: str, modelo: str) -> ConsumoLLM:
    return ConsumoLLM(agente=agente, modelo=modelo, tokens_entrada=100, tokens_salida=50)


class ClienteGuionado(ClienteLLM):
    """Devuelve las respuestas en orden y guarda las conversaciones recibidas.

    Cada respuesta puede ser un texto o una lista de ``LlamadaPedida`` (el modelo
    pide herramientas). En ``conversar`` el texto llega en trozos de 10 caracteres
    para imitar el streaming.
    """

    def __init__(self, *respuestas: str | list[LlamadaPedida]) -> None:
        self._respuestas = list(respuestas)
        self.llamadas: list[list[Mensaje]] = []
        self.herramientas_ofrecidas: list[list[str]] = []

    def completar(
        self,
        agente: str,
        mensajes: list[Mensaje],
        modelo: str,
        temperatura: float,
        max_tokens: int,
    ) -> RespuestaLLM:
        self.llamadas.append(list(mensajes))
        texto = self._respuestas.pop(0)
        assert isinstance(texto, str)
        return RespuestaLLM(texto=texto, consumo=_consumo(agente, modelo))

    def conversar(
        self,
        agente: str,
        mensajes: list[Mensaje],
        herramientas: list[DefinicionHerramienta],
        modelo: str,
        temperatura: float,
        max_tokens: int,
    ) -> Iterator[TextoParcial | RespuestaModelo]:
        self.llamadas.append(list(mensajes))
        self.herramientas_ofrecidas.append([h.nombre for h in herramientas])
        respuesta = self._respuestas.pop(0)
        if isinstance(respuesta, list):
            yield RespuestaModelo(texto="", llamadas=respuesta, consumo=_consumo(agente, modelo))
            return
        for i in range(0, len(respuesta), 10):
            yield TextoParcial(texto=respuesta[i : i + 10])
        yield RespuestaModelo(texto=respuesta, llamadas=[], consumo=_consumo(agente, modelo))


def pedir(nombre: str, argumentos: str = "{}", id_: str = "c1") -> LlamadaPedida:
    return LlamadaPedida(id=id_, nombre=nombre, argumentos=argumentos)
