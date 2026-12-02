"""Embeddings remotos (OpenRouter vía LangChain), sin red."""

from typing import Any

import pytest

from qa_stories.config import Configuracion
from qa_stories.persistence.embeddings import (
    DimensionIncorrecta,
    EmbeddingsRemotos,
    ErrorDeEmbeddings,
    TextoDemasiadoLargo,
)


class ProveedorFalso:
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


def remotos(proveedor: Any, dimension: int = 4, max_tokens: int = 100) -> EmbeddingsRemotos:
    return EmbeddingsRemotos("prov/emb", "llave", "https://x", dimension, max_tokens, proveedor)


def test_genera_un_vector_por_texto_en_orden() -> None:
    proveedor = ProveedorFalso()
    vectores = remotos(proveedor).generar(["uno", "dos"])
    assert vectores == [[0.0] * 4, [1.0] * 4]
    assert proveedor.pedidos == [["uno", "dos"]]


def test_sin_textos_no_llama_al_proveedor() -> None:
    proveedor = ProveedorFalso()
    assert remotos(proveedor).generar([]) == []
    assert proveedor.pedidos == []


def test_dimension_incorrecta_falla_con_mensaje_claro() -> None:
    with pytest.raises(DimensionIncorrecta, match="QA_DIMS_EMBEDDINGS"):
        remotos(ProveedorFalso(dimension=3)).generar(["hola"])


def test_texto_demasiado_largo_se_rechaza_sin_truncar() -> None:
    proveedor = ProveedorFalso()
    with pytest.raises(TextoDemasiadoLargo, match="QA_MAX_TOKENS_EMBEDDINGS"):
        remotos(proveedor, max_tokens=10).generar(["corto", "x" * 100])
    assert proveedor.pedidos == []  # no se mandó nada


def test_error_del_proveedor() -> None:
    with pytest.raises(ErrorDeEmbeddings, match="prov/emb"):
        remotos(ProveedorFalso(falla=RuntimeError("503"))).generar(["hola"])


def test_desde_configuracion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "llave")
    monkeypatch.setenv("QA_MODELO_EMBEDDINGS", "prov/emb")
    monkeypatch.setenv("QA_DIMS_EMBEDDINGS", "1024")
    embeddings = EmbeddingsRemotos.desde_configuracion(Configuracion())
    assert (embeddings.modelo, embeddings.dimension) == ("prov/emb", 1024)
    for input_type in ("document", "query"):
        cliente = embeddings._clientes[input_type]  # input_type: ignore[index]
        assert cliente.model == "prov/emb"
        assert cliente.openai_api_base == Configuracion().openrouter_url
        assert cliente.check_embedding_ctx_length is False
        # Perplexity (y otros) exigen input_type; LangChain no lo manda solo.
        assert cliente.model_kwargs == {"extra_body": {"input_type": input_type}}


def test_consulta_y_documentos_usan_su_propio_tipo() -> None:
    embeddings = EmbeddingsRemotos("prov/emb", "llave", "https://x", 4, 100)
    documentos, consultas = ProveedorFalso(), ProveedorFalso()
    embeddings._clientes = {"document": documentos, "query": consultas}
    embeddings.generar(["a", "b"])
    assert embeddings.generar_consulta("¿qué?") == [0.0] * 4
    assert documentos.pedidos == [["a", "b"]]
    assert consultas.pedidos == [["¿qué?"]]
