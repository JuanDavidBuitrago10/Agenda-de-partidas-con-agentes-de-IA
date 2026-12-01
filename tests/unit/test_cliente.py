"""Modelo de chat (OpenRouter vía LangChain) y registro de consumo (RNF-03, RNF-09)."""

import logging
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_openai import ChatOpenAI
from tests.unit.clientes_falsos import ModeloGuionado

from qa_historias.agentes.cliente import RegistroConsumo, crear_modelo_chat
from qa_historias.config import Configuracion, ConfiguracionIncompleta


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> Configuracion:
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "llave-de-prueba")
    monkeypatch.setenv("QA_MODELO_QA", "proveedor/modelo-qa")
    monkeypatch.setenv("QA_TEMPERATURA_QA", "0.3")
    monkeypatch.setenv("QA_MAX_TOKENS_QA", "777")
    return Configuracion()


def test_el_modelo_sale_de_la_configuracion(config: Configuracion) -> None:
    modelo = crear_modelo_chat(config, "qa")
    assert isinstance(modelo, ChatOpenAI)
    assert modelo.model_name == "proveedor/modelo-qa"
    assert modelo.openai_api_base == config.openrouter_url
    assert modelo.temperature == 0.3
    assert modelo.max_retries == 0  # los reintentos los decide cada agente


def test_max_tokens_y_costo_viajan_en_el_cuerpo(config: Configuracion) -> None:
    carga = crear_modelo_chat(config, "qa")._get_request_payload([HumanMessage(content="hola")])  # type: ignore[attr-defined]
    assert carga["extra_body"] == {"usage": {"include": True}, "max_tokens": 777}
    assert "max_completion_tokens" not in carga


def test_las_trazas_llevan_el_agente(config: Configuracion) -> None:
    modelo = crear_modelo_chat(config, "qa")
    assert modelo.tags == ["agente:qa"]
    assert modelo.metadata is not None and modelo.metadata["agente"] == "qa"


def test_sin_modelo_configurado_falla_con_mensaje_claro(
    config: Configuracion, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_MODELO_ESTRUCTURADOR", "")
    with pytest.raises(ConfiguracionIncompleta, match="QA_MODELO_ESTRUCTURADOR"):
        crear_modelo_chat(Configuracion(), "estructurador")


def test_registro_de_consumo_con_modelo_falso(caplog: pytest.LogCaptureFixture) -> None:
    registro = RegistroConsumo("qa")
    with caplog.at_level(logging.INFO):
        ModeloGuionado("hola").invoke("pregunta", config={"callbacks": [registro]})
    [consumo] = registro.consumos
    assert (consumo.agente, consumo.modelo) == ("qa", "modelo-falso")
    assert (consumo.tokens_entrada, consumo.tokens_salida) == (100, 50)
    assert consumo.costo_usd is None
    assert any(getattr(r, "consumo", None) == consumo.model_dump() for r in caplog.records)


def test_registro_toma_el_costo_que_informa_openrouter() -> None:
    registro = RegistroConsumo("estructurador")
    respuesta = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="x"))]],
        llm_output={
            "model_name": "proveedor/real",
            "token_usage": {"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.0042},
        },
    )
    registro.on_llm_end(respuesta, run_id=uuid.uuid4())
    [consumo] = registro.consumos
    assert consumo.modelo == "proveedor/real"
    assert (consumo.tokens_entrada, consumo.tokens_salida) == (12, 3)
    assert consumo.costo_usd == pytest.approx(0.0042)
