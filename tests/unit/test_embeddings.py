"""Embeddings remotos (OpenRouter vía LangChain), sin red."""

from typing import Any

import pytest

from qa_stories.config import Settings
from qa_stories.persistence.embeddings import (
    EmbeddingsError,
    RemoteEmbeddings,
    TextTooLong,
    WrongDimension,
)


class FakeProvider:
    """Imita ``OpenAIEmbeddings.embed_documents``."""

    def __init__(self, dimension: int = 4, falla: Exception | None = None) -> None:
        self.dimension = dimension
        self.falla = falla
        self.pedidos: list[list[str]] = []

    def embed_documents(self, textos: list[str]) -> list[list[float]]:
        self.pedidos.append(textos)
        if self.falla:
            raise self.falla
        return [[float(i)] * self.dimension for i, _ in enumerate(textos)]


def remotos(proveedor: Any, dimension: int = 4, max_tokens: int = 100) -> RemoteEmbeddings:
    return RemoteEmbeddings("prov/emb", "llave", "https://x", dimension, max_tokens, proveedor)


def test_genera_un_vector_por_texto_en_orden() -> None:
    proveedor = FakeProvider()
    vectors = remotos(proveedor).generate(["uno", "dos"])
    assert vectors == [[0.0] * 4, [1.0] * 4]
    assert proveedor.pedidos == [["uno", "dos"]]


def test_sin_textos_no_llama_al_proveedor() -> None:
    proveedor = FakeProvider()
    assert remotos(proveedor).generate([]) == []
    assert proveedor.pedidos == []


def test_dimension_incorrecta_falla_con_mensaje_claro() -> None:
    with pytest.raises(WrongDimension, match="QA_DIMS_EMBEDDINGS"):
        remotos(FakeProvider(dimension=3)).generate(["hola"])


def test_texto_demasiado_largo_se_rechaza_sin_truncar() -> None:
    proveedor = FakeProvider()
    with pytest.raises(TextTooLong, match="QA_MAX_TOKENS_EMBEDDINGS"):
        remotos(proveedor, max_tokens=10).generate(["corto", "x" * 100])
    assert proveedor.pedidos == []  # no se mandó nada


def test_error_del_proveedor() -> None:
    with pytest.raises(EmbeddingsError, match="prov/emb"):
        remotos(FakeProvider(falla=RuntimeError("503"))).generate(["hola"])


def test_desde_configuracion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "llave")
    monkeypatch.setenv("QA_MODELO_EMBEDDINGS", "prov/emb")
    monkeypatch.setenv("QA_DIMS_EMBEDDINGS", "1024")
    embeddings = RemoteEmbeddings.from_config(Settings())
    assert (embeddings.model, embeddings.dimension) == ("prov/emb", 1024)
    for input_type in ("document", "query"):
        client = embeddings._clients[input_type]  # input_type: ignore[index]
        assert client.model == "prov/emb"
        assert client.openai_api_base == Settings().openrouter_url
        assert client.check_embedding_ctx_length is False
        # Perplexity (y otros) exigen input_type; LangChain no lo manda solo.
        assert client.model_kwargs == {
            "extra_body": {"input_type": input_type, "provider": {"data_collection": "deny"}}
        }


def test_consulta_y_documentos_usan_su_propio_tipo() -> None:
    embeddings = RemoteEmbeddings("prov/emb", "llave", "https://x", 4, 100)
    documentos, consultas = FakeProvider(), FakeProvider()
    embeddings._clients = {"document": documentos, "query": consultas}
    embeddings.generate(["a", "b"])
    assert embeddings.generate_query("¿qué?") == [0.0] * 4
    assert documentos.pedidos == [["a", "b"]]
    assert consultas.pedidos == [["¿qué?"]]
