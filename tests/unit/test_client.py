"""Modelo de chat (OpenRouter vía LangChain) y registro de consumo (RNF-03, RNF-09)."""

import logging
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_openai import ChatOpenAI
from tests.unit.fake_clients import ScriptedModel

from qa_stories.agents.client import UsageRecorder, create_chat_model
from qa_stories.config import MissingSetting, Settings


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "llave-de-prueba")
    monkeypatch.setenv("QA_MODELO_QA", "proveedor/modelo-qa")
    monkeypatch.setenv("QA_TEMPERATURA_QA", "0.3")
    monkeypatch.setenv("QA_MAX_TOKENS_QA", "777")
    return Settings()


def test_el_modelo_sale_de_la_configuracion(config: Settings) -> None:
    model = create_chat_model(config, "qa")
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "proveedor/modelo-qa"
    assert model.openai_api_base == config.openrouter_url
    assert model.temperature == 0.3
    assert model.max_retries == 0  # los reintentos los decide cada agente


def test_max_tokens_y_costo_viajan_en_el_cuerpo(config: Settings) -> None:
    carga = create_chat_model(config, "qa")._get_request_payload([HumanMessage(content="hola")])  # type: ignore[attr-defined]
    assert carga["extra_body"] == {
        "usage": {"include": True},
        "max_tokens": 777,
        "provider": {"data_collection": "deny"},
    }
    assert "max_completion_tokens" not in carga


def test_las_trazas_llevan_el_agente(config: Settings) -> None:
    model = create_chat_model(config, "qa")
    assert model.tags == ["agent:qa"]
    assert model.metadata is not None and model.metadata["agent"] == "qa"


def test_sin_modelo_configurado_falla_con_mensaje_claro(
    config: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_MODELO_ESTRUCTURADOR", "")
    with pytest.raises(MissingSetting, match="QA_MODELO_ESTRUCTURADOR"):
        create_chat_model(Settings(), "structurer")


def test_registro_de_consumo_con_modelo_falso(caplog: pytest.LogCaptureFixture) -> None:
    record = UsageRecorder("qa")
    with caplog.at_level(logging.INFO):
        ScriptedModel("hola").invoke("pregunta", config={"callbacks": [record]})
    [usage] = record.usages
    assert (usage.agent, usage.model) == ("qa", "modelo-falso")
    assert (usage.input_tokens, usage.output_tokens) == (100, 50)
    assert usage.cost_usd is None
    assert any(getattr(r, "usage", None) == usage.model_dump() for r in caplog.records)


def test_registro_toma_el_costo_que_informa_openrouter() -> None:
    record = UsageRecorder("structurer")
    reply = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="x"))]],
        llm_output={
            "model_name": "proveedor/real",
            "token_usage": {"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.0042},
        },
    )
    record.on_llm_end(reply, run_id=uuid.uuid4())
    [usage] = record.usages
    assert usage.model == "proveedor/real"
    assert (usage.input_tokens, usage.output_tokens) == (12, 3)
    assert usage.cost_usd == pytest.approx(0.0042)


# --- Streaming logs (cost and model name) ------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "name"),
    [
        ("anthropic/claude-sonnet-5.5anthropic/claude-sonnet-5.5", "anthropic/claude-sonnet-5.5"),
        ("a/ba/ba/b", "a/b"),
        ("google/gemini-3.5-flash-lite", "google/gemini-3.5-flash-lite"),
        ("", ""),
    ],
)
def test_single_name_undoes_the_streaming_concatenation(raw: str, name: str) -> None:
    from qa_stories.agents.client import single_name

    assert single_name(raw) == name


def test_the_last_streaming_chunk_keeps_the_cost(config: Settings) -> None:
    from langchain_core.messages import AIMessageChunk

    model = create_chat_model(config, "qa")
    last = {
        "id": "gen-1",
        "model": "proveedor/modelo-qa",
        "choices": [],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "cost": 0.0123,
        },
    }
    middle = {"id": "gen-1", "choices": [{"index": 0, "delta": {"content": "hola"}}]}

    with_cost = model._convert_chunk_to_generation_chunk(last, AIMessageChunk, {})  # type: ignore[attr-defined]
    without = model._convert_chunk_to_generation_chunk(middle, AIMessageChunk, {})  # type: ignore[attr-defined]

    assert with_cost.message.response_metadata["cost_usd"] == pytest.approx(0.0123)
    assert "cost_usd" not in without.message.response_metadata


def test_usage_reads_the_streamed_cost_and_a_clean_model_name() -> None:
    message = AIMessage(
        content="hola",
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        response_metadata={"model_name": "m/xm/x", "cost_usd": 0.0123},
    )
    recorder = UsageRecorder("qa")

    recorder.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=uuid.uuid4()
    )

    (usage,) = recorder.usages
    assert (usage.model, usage.cost_usd) == ("m/x", pytest.approx(0.0123))


def test_structured_output_chunks_keep_tokens_and_cost(config: Settings) -> None:
    # The planner streams through beta.chat.completions.stream: usage comes wrapped.
    from langchain_core.messages import AIMessageChunk

    model = create_chat_model(config, "qa")
    wrapped = {
        "type": "chunk",
        "chunk": {
            "id": "gen-2",
            "choices": [],
            "usage": {"prompt_tokens": 256, "completion_tokens": 59, "cost": 0.0002},
        },
    }

    generation = model._convert_chunk_to_generation_chunk(wrapped, AIMessageChunk, {})  # type: ignore[attr-defined]

    assert generation.message.usage_metadata["input_tokens"] == 256
    assert generation.message.usage_metadata["output_tokens"] == 59
    assert generation.message.response_metadata["cost_usd"] == pytest.approx(0.0002)


def test_every_chat_model_only_uses_providers_that_do_not_keep_the_data(config: Settings) -> None:
    from qa_stories.agents.client import create_model_by_id

    model = create_model_by_id(config, "v/vision", 100, "vision")
    payload = model._get_request_payload([HumanMessage(content="hola")])  # type: ignore[attr-defined]

    assert payload["extra_body"]["provider"] == {"data_collection": "deny"}


@pytest.mark.parametrize("variable", ["QA_MODELO_QA", "QA_MODELO_VISION", "QA_MODELO_EMBEDDINGS"])
def test_free_models_are_rejected(monkeypatch: pytest.MonkeyPatch, variable: str) -> None:
    from pydantic import ValidationError

    monkeypatch.setenv(variable, "some/model:free")
    with pytest.raises(ValidationError, match=f"{variable} usa un modelo gratuito"):
        Settings()
