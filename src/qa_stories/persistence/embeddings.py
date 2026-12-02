"""Embeddings de los fragmentos.

Decisiones:

- **Embeddings remotos vía OpenRouter**: misma llave y URL que los modelos de
  chat, sin descargar modelos ni instalar PyTorch. Se usa ``OpenAIEmbeddings``
  de LangChain, porque OpenRouter expone la API de embeddings de OpenAI. El
  nombre del modelo sale de ``QA_MODELO_EMBEDDINGS`` (RNF-03).
- **Interfaz propia**: el pipeline y la búsqueda dependen de
  ``GeneradorEmbeddings``. Las pruebas usan uno falso y determinista.
- **Dimensión configurable pero verificada**: la columna es ``vector(N)`` (ver la
  migración vigente) y ``QA_DIMS_EMBEDDINGS`` debe coincidir. Si el modelo
  devuelve otra dimensión se falla con un mensaje claro, no con un error
  críptico de Postgres.
- **Documentos y consultas por separado** (como ``embed_documents`` y
  ``embed_query`` de LangChain): algunos modelos (por ejemplo, los de Perplexity)
  exigen ``input_type`` y producen vectores distintos para lo que se indexa y
  para lo que se busca. Se manda siempre: ``document`` al guardar, ``query`` al
  buscar.
- **Nada se trunca en silencio**: un texto que supera ``QA_MAX_TOKENS_EMBEDDINGS``
  se rechaza. El conteo es una estimación (no hay tokenizador del modelo remoto),
  conservadora a propósito.
"""

import math
from abc import ABC, abstractmethod
from typing import Any, Literal

from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from qa_stories.config import Configuracion

# Estimación conservadora: en español un token ronda los 4 caracteres; con 3 se
# sobreestima, así un texto aceptado nunca supera el límite real.
CARACTERES_POR_TOKEN = 3
# Textos por petición: los fragmentos son cortos, y lotes moderados evitan
# rechazos por tamaño de cuerpo en el proveedor.
TAMANO_LOTE = 64


class DimensionIncorrecta(ValueError):
    """El modelo de embeddings no produce vectores de la dimensión del esquema."""


class TextoDemasiadoLargo(ValueError):
    """Un texto supera el tope de tokens configurado para embeddings."""


class ErrorDeEmbeddings(RuntimeError):
    """El proveedor de embeddings respondió con un error."""


TipoEntrada = Literal["document", "query"]


class GeneradorEmbeddings(ABC):
    @property
    @abstractmethod
    def modelo(self) -> str:
        """Nombre del modelo; se guarda en cada fragmento (RF-09)."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensión de los vectores; debe coincidir con la columna ``vector(N)``."""

    @abstractmethod
    def generar(self, textos: list[str]) -> list[list[float]]:
        """Un vector de ``dimension`` floats por texto **a indexar**, en el mismo orden."""

    def generar_consulta(self, text: str) -> list[float]:
        """El vector de un texto **de búsqueda**. Por defecto, igual que un documento."""
        [vector] = self.generar([text])
        return vector


def estimar_tokens(text: str) -> int:
    return math.ceil(len(text) / CARACTERES_POR_TOKEN)


class EmbeddingsRemotos(GeneradorEmbeddings):
    """Embeddings de un modelo remoto en OpenRouter, a través de LangChain."""

    def __init__(
        self,
        modelo: str,
        api_key: str,
        url: str,
        dimension: int,
        max_tokens: int,
        cliente: Any = None,
    ) -> None:
        self._nombre = modelo
        self._dimension = dimension
        self._max_tokens = max_tokens

        def crear(input_type: TipoEntrada) -> Any:
            # ``cliente`` permite inyectar un doble en las pruebas (sin red). Se tipa
            # como Any: basta con que tenga ``embed_documents``.
            if cliente is not None:
                return cliente
            return OpenAIEmbeddings(
                model=modelo,
                openai_api_key=SecretStr(api_key),
                openai_api_base=url,
                # El chequeo de contexto de LangChain usa tiktoken, que solo sirve
                # para modelos de OpenAI: aquí el tope lo aplica ``_generar``.
                check_embedding_ctx_length=False,
                chunk_size=TAMANO_LOTE,
                # ``input_type`` no es un parámetro del SDK de OpenAI: va en el cuerpo.
                model_kwargs={"extra_body": {"input_type": input_type}},
            )

        self._clientes: dict[TipoEntrada, Any] = {t: crear(t) for t in ("document", "query")}

    @classmethod
    def desde_configuracion(cls, config: Configuracion) -> "EmbeddingsRemotos":
        """Único punto donde se construye el generador real desde ``.env``."""
        return cls(
            modelo=config.requerir("modelo_embeddings"),
            api_key=config.requerir("openrouter_api_key"),
            url=config.openrouter_url,
            dimension=config.dims_embeddings,
            max_tokens=config.max_tokens_embeddings,
        )

    @property
    def modelo(self) -> str:
        return self._nombre

    @property
    def dimension(self) -> int:
        return self._dimension

    def generar(self, textos: list[str]) -> list[list[float]]:
        return self._generar(textos, "document")

    def generar_consulta(self, text: str) -> list[float]:
        [vector] = self._generar([text], "query")
        return vector

    def _generar(self, textos: list[str], input_type: TipoEntrada) -> list[list[float]]:
        if not textos:
            return []
        for index, text in enumerate(textos):
            tokens = estimar_tokens(text)
            if tokens > self._max_tokens:
                raise TextoDemasiadoLargo(
                    f"El texto {index} tiene unos {tokens} tokens; el tope es "
                    f"{self._max_tokens} (QA_MAX_TOKENS_EMBEDDINGS). Divide el fragmento."
                )
        try:
            vectores: list[list[float]] = self._clientes[input_type].embed_documents(textos)
        except Exception as error:  # el SDK tiene muchas excepciones; todas son "falló"
            raise ErrorDeEmbeddings(
                f"Falló la llamada al modelo de embeddings {self._nombre}: {error}"
            ) from error

        if len(vectores) != len(textos):
            raise ErrorDeEmbeddings(
                f"El modelo {self._nombre} devolvió {len(vectores)} vectores para "
                f"{len(textos)} textos"
            )
        for vector in vectores:
            if len(vector) != self._dimension:
                raise DimensionIncorrecta(
                    f"El modelo {self._nombre} produce vectores de {len(vector)} dimensiones; "
                    f"se esperaban {self._dimension} (QA_DIMS_EMBEDDINGS y la columna "
                    "vector(N)). Elige otro modelo o agrega una migración."
                )
        return [[float(x) for x in vector] for vector in vectores]
