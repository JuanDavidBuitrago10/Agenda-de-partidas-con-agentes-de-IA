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

from qa_stories.config import PRIVATE_PROVIDER, Settings

# Estimación conservadora: en español un token ronda los 4 caracteres; con 3 se
# sobreestima, así un texto aceptado nunca supera el límite real.
CHARS_PER_TOKEN = 3
# Textos por petición: los fragmentos son cortos, y lotes moderados evitan
# rechazos por tamaño de cuerpo en el proveedor.
BATCH_SIZE = 64


class WrongDimension(ValueError):
    """El modelo de embeddings no produce vectores de la dimensión del esquema."""


class TextTooLong(ValueError):
    """Un texto supera el tope de tokens configurado para embeddings."""


class EmbeddingsError(RuntimeError):
    """El proveedor de embeddings respondió con un error."""


InputType = Literal["document", "query"]


class EmbeddingGenerator(ABC):
    @property
    @abstractmethod
    def model(self) -> str:
        """Nombre del modelo; se guarda en cada fragmento (RF-09)."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensión de los vectores; debe coincidir con la columna ``vector(N)``."""

    @abstractmethod
    def generate(self, texts: list[str]) -> list[list[float]]:
        """Un vector de ``dimension`` floats por texto **a indexar**, en el mismo orden."""

    def generate_query(self, text: str) -> list[float]:
        """El vector de un texto **de búsqueda**. Por defecto, igual que un documento."""
        [vector] = self.generate([text])
        return vector


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


class RemoteEmbeddings(EmbeddingGenerator):
    """Embeddings de un modelo remoto en OpenRouter, a través de LangChain."""

    def __init__(
        self,
        model: str,
        api_key: str,
        url: str,
        dimension: int,
        max_tokens: int,
        client: Any = None,
    ) -> None:
        self._model_name = model
        self._dimension = dimension
        self._max_tokens = max_tokens

        def create(input_type: InputType) -> Any:
            # ``cliente`` permite inyectar un doble en las pruebas (sin red). Se tipa
            # como Any: basta con que tenga ``embed_documents``.
            if client is not None:
                return client
            return OpenAIEmbeddings(
                model=model,
                openai_api_key=SecretStr(api_key),
                openai_api_base=url,
                # El chequeo de contexto de LangChain usa tiktoken, que solo sirve
                # para modelos de OpenAI: aquí el tope lo aplica ``_generar``.
                check_embedding_ctx_length=False,
                chunk_size=BATCH_SIZE,
                # ``input_type`` no es un parámetro del SDK de OpenAI: va en el cuerpo.
                model_kwargs={
                    "extra_body": {"input_type": input_type, "provider": PRIVATE_PROVIDER}
                },
            )

        self._clients: dict[InputType, Any] = {t: create(t) for t in ("document", "query")}

    @classmethod
    def from_config(cls, config: Settings) -> "RemoteEmbeddings":
        """Único punto donde se construye el generador real desde ``.env``."""
        return cls(
            model=config.require("embeddings_model"),
            api_key=config.require("openrouter_api_key"),
            url=config.openrouter_url,
            dimension=config.embeddings_dims,
            max_tokens=config.embeddings_max_tokens,
        )

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def generate(self, texts: list[str]) -> list[list[float]]:
        return self._generate(texts, "document")

    def generate_query(self, text: str) -> list[float]:
        [vector] = self._generate([text], "query")
        return vector

    def _generate(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        if not texts:
            return []
        for index, text in enumerate(texts):
            tokens = estimate_tokens(text)
            if tokens > self._max_tokens:
                raise TextTooLong(
                    f"El texto {index} tiene unos {tokens} tokens; el tope es "
                    f"{self._max_tokens} (QA_MAX_TOKENS_EMBEDDINGS). Divide el fragmento."
                )
        try:
            vectors: list[list[float]] = self._clients[input_type].embed_documents(texts)
        except Exception as error:  # el SDK tiene muchas excepciones; todas son "falló"
            raise EmbeddingsError(
                f"Falló la llamada al modelo de embeddings {self._model_name}: {error}"
            ) from error

        if len(vectors) != len(texts):
            raise EmbeddingsError(
                f"El modelo {self._model_name} devolvió {len(vectors)} vectores para "
                f"{len(texts)} textos"
            )
        for vector in vectors:
            if len(vector) != self._dimension:
                raise WrongDimension(
                    f"El modelo {self._model_name} produce vectores de {len(vector)} dimensiones; "
                    f"se esperaban {self._dimension} (QA_DIMS_EMBEDDINGS y la columna "
                    "vector(N)). Elige otro modelo o agrega una migración."
                )
        return [[float(x) for x in vector] for vector in vectors]
