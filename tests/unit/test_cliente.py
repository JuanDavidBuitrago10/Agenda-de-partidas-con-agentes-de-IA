"""Cliente de OpenRouter con un SDK simulado (sin red). RNF-09: registro de tokens."""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from qa_historias.agentes.cliente import ClienteOpenRouter, ErrorDelModelo, Mensaje
from qa_historias.logs import configurar_logs, contexto_reunion


class SdkFalso:
    """Imita ``client.chat.completions.create`` del SDK de OpenAI."""

    def __init__(self, respuesta: Any = None, error: Exception | None = None) -> None:
        self.argumentos: dict[str, Any] = {}
        self._respuesta = respuesta
        self._error = error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._crear))

    def _crear(self, **argumentos: Any) -> Any:
        self.argumentos = argumentos
        if self._error:
            raise self._error
        return self._respuesta


def respuesta(texto: str | None, costo: float | None = 0.0123) -> Any:
    uso = SimpleNamespace(prompt_tokens=1200, completion_tokens=800, cost=costo)
    mensaje = SimpleNamespace(content=texto)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=mensaje)], usage=uso, model="proveedor/modelo-x"
    )


MENSAJES = [Mensaje(rol="system", contenido="sé breve"), Mensaje(rol="user", contenido="hola")]


def completar(sdk: SdkFalso) -> Any:
    cliente = ClienteOpenRouter("llave", "https://ejemplo", sdk=sdk)
    return cliente.completar("estructurador", MENSAJES, "proveedor/modelo-x", 0.0, 500)


def test_envia_mensajes_y_parametros() -> None:
    sdk = SdkFalso(respuesta("{}"))
    completar(sdk)
    assert sdk.argumentos["model"] == "proveedor/modelo-x"
    assert sdk.argumentos["messages"] == [
        {"role": "system", "content": "sé breve"},
        {"role": "user", "content": "hola"},
    ]
    assert sdk.argumentos["temperature"] == 0.0
    assert sdk.argumentos["max_tokens"] == 500
    assert sdk.argumentos["extra_body"] == {"usage": {"include": True}}


def test_devuelve_texto_y_consumo() -> None:
    resultado = completar(SdkFalso(respuesta("hola")))
    assert resultado.texto == "hola"
    assert resultado.consumo.tokens_entrada == 1200
    assert resultado.consumo.tokens_salida == 800
    assert resultado.consumo.costo_usd == pytest.approx(0.0123)
    assert resultado.consumo.agente == "estructurador"


def test_costo_es_opcional() -> None:
    assert completar(SdkFalso(respuesta("x", costo=None))).consumo.costo_usd is None


def test_respuesta_vacia_es_error() -> None:
    with pytest.raises(ErrorDelModelo, match="vacía"):
        completar(SdkFalso(respuesta(None)))


def test_error_del_sdk_se_traduce() -> None:
    with pytest.raises(ErrorDelModelo, match="modelo-x"):
        completar(SdkFalso(error=TimeoutError("sin respuesta")))


def test_registra_consumo_con_reunion_id(capsys: pytest.CaptureFixture[str]) -> None:
    configurar_logs("INFO")
    with contexto_reunion("sim-2611"):
        completar(SdkFalso(respuesta("x")))
    lineas = [json.loads(t) for t in capsys.readouterr().err.splitlines() if t.strip()]
    consumo = next(linea for linea in lineas if linea["mensaje"] == "llamada a modelo")
    assert consumo["reunion_id"] == "sim-2611"
    assert consumo["consumo"]["tokens_entrada"] == 1200
    assert consumo["consumo"]["costo_usd"] == pytest.approx(0.0123)


def test_la_llave_no_aparece_en_repr() -> None:
    from qa_historias.config import Configuracion

    config = Configuracion(openrouter_api_key="sk-secreta")  # type: ignore[arg-type]
    assert "sk-secreta" not in repr(config)
    assert config.requerir("openrouter_api_key") == "sk-secreta"
