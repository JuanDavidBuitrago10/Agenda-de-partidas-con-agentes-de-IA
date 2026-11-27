"""Cliente de modelo falso para pruebas: responde textos predefinidos, sin red."""

from qa_historias.agentes.cliente import ClienteLLM, ConsumoLLM, Mensaje, RespuestaLLM


class ClienteGuionado(ClienteLLM):
    """Devuelve las respuestas en orden y guarda las conversaciones recibidas."""

    def __init__(self, *respuestas: str) -> None:
        self._respuestas = list(respuestas)
        self.llamadas: list[list[Mensaje]] = []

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
        return RespuestaLLM(
            texto=texto,
            consumo=ConsumoLLM(agente=agente, modelo=modelo, tokens_entrada=100, tokens_salida=50),
        )
