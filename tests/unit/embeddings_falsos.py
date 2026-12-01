"""Embeddings falsos y deterministas para pruebas, sin descargar modelos.

Cada palabra suma 1 en una posición derivada de su hash; luego se normaliza.
Textos que comparten palabras quedan cerca: alcanza para probar filtros y orden
de la búsqueda, aunque no entienda sinónimos.
"""

import hashlib
import math
import re

from qa_historias.persistencia.embeddings import GeneradorEmbeddings

# Igual que la columna vector(1024) de la migración 002.
DIMENSION = 1024


class EmbeddingsFalsos(GeneradorEmbeddings):
    def __init__(self, nombre: str = "falso-v1") -> None:
        self._nombre = nombre
        self.llamadas = 0

    @property
    def modelo(self) -> str:
        return self._nombre

    @property
    def dimension(self) -> int:
        return DIMENSION

    def generar(self, textos: list[str]) -> list[list[float]]:
        self.llamadas += 1
        return [self._vector(t) for t in textos]

    @staticmethod
    def _vector(texto: str) -> list[float]:
        vector = [0.0] * DIMENSION
        for palabra in re.findall(r"\w+", texto.lower()):
            indice = int(hashlib.md5(palabra.encode()).hexdigest(), 16) % DIMENSION
            vector[indice] += 1.0
        norma = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norma for x in vector]
