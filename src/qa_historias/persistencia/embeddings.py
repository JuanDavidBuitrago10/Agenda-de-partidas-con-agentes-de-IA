"""Embeddings de los fragmentos.

Decisiones:

- **Modelo local por defecto** (sección 7): no depende de otra llave de API. El
  nombre del modelo sale de ``QA_MODELO_EMBEDDINGS`` (RNF-03).
- **Interfaz propia**: el pipeline y la búsqueda dependen de
  ``GeneradorEmbeddings``. Las pruebas usan uno falso y determinista, y cambiar
  de proveedor (por ejemplo a una API) solo agrega una implementación.
- **Carga diferida**: importar ``sentence_transformers`` trae PyTorch y tarda
  varios segundos. Solo se hace al generar el primer vector, así los comandos
  que no lo necesitan siguen siendo rápidos.
- **Dimensión fija**: la columna es ``vector(384)``. Si el modelo configurado
  produce otra dimensión, se falla con un mensaje claro en lugar de un error
  críptico de Postgres.
"""

from abc import ABC, abstractmethod
from typing import Any

DIMENSION = 384  # debe coincidir con vector(384) en la migración


class DimensionIncorrecta(ValueError):
    """El modelo de embeddings no produce vectores de la dimensión del esquema."""


class GeneradorEmbeddings(ABC):
    @property
    @abstractmethod
    def modelo(self) -> str:
        """Nombre del modelo; se guarda en cada fragmento (RF-09)."""

    @abstractmethod
    def generar(self, textos: list[str]) -> list[list[float]]:
        """Un vector de ``DIMENSION`` floats por texto, en el mismo orden."""


class EmbeddingsLocales(GeneradorEmbeddings):
    """sentence-transformers en la máquina local."""

    def __init__(self, modelo: str) -> None:
        self._nombre = modelo
        self._modelo: Any = None

    @property
    def modelo(self) -> str:
        return self._nombre

    def _cargar(self) -> Any:
        if self._modelo is None:
            from sentence_transformers import SentenceTransformer

            self._modelo = SentenceTransformer(self._nombre)
            dimension = self._modelo.get_embedding_dimension()
            if dimension != DIMENSION:
                raise DimensionIncorrecta(
                    f"El modelo {self._nombre} produce vectores de {dimension} dimensiones; "
                    f"el esquema usa {DIMENSION}. Elige otro modelo o agrega una migración."
                )
        return self._modelo

    def generar(self, textos: list[str]) -> list[list[float]]:
        if not textos:
            return []
        # Normalizados: con la distancia coseno de pgvector el orden no cambia,
        # y los vectores quedan comparables entre sí.
        vectores = self._cargar().encode(textos, normalize_embeddings=True)
        return [[float(x) for x in vector] for vector in vectores]
