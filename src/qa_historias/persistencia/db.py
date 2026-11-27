"""Conexión a Postgres y migraciones.

Migraciones: cada archivo ``migraciones/NNN_nombre.sql`` se aplica una sola vez,
en orden, dentro de su propia transacción, y queda anotado en
``migraciones_aplicadas``. Aplicarlas es idempotente: se puede llamar al
arrancar cualquier comando que use la base.
"""

import logging
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

log = logging.getLogger(__name__)

DIR_MIGRACIONES = Path(__file__).parent / "migraciones"


class BaseNoDisponible(RuntimeError):
    """No se pudo conectar a Postgres."""


def conectar(url: str) -> psycopg.Connection[tuple[object, ...]]:
    """Abre una conexión. ``register_vector`` permite pasar listas de floats a
    columnas ``vector`` y leerlas de vuelta.

    ``autocommit=True`` es indispensable con el estilo de este proyecto: las
    transacciones se marcan explícitamente con ``with conexion.transaction():``.
    Sin autocommit, psycopg abre una transacción implícita en la primera consulta
    suelta, los bloques ``transaction()`` posteriores quedan como *savepoints*
    dentro de ella, y al cerrar la conexión **todo se deshace**. Con autocommit,
    cada bloque ``transaction()`` es una transacción real que se confirma al
    salir, y las lecturas sueltas no dejan nada abierto.
    """
    try:
        conexion = psycopg.connect(url, autocommit=True)
    except psycopg.OperationalError as error:
        raise BaseNoDisponible(
            f"No se pudo conectar a Postgres ({error}). ¿Está corriendo docker compose up -d?"
        ) from error
    # La extensión debe existir antes de registrar el tipo ``vector``.
    with conexion.transaction():
        conexion.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conexion)
    return conexion


def aplicar_migraciones(conexion: psycopg.Connection[tuple[object, ...]]) -> list[str]:
    """Aplica las migraciones pendientes y devuelve sus nombres."""
    with conexion.transaction():
        conexion.execute(
            """
            CREATE TABLE IF NOT EXISTS migraciones_aplicadas (
                nombre      text PRIMARY KEY,
                aplicada_en timestamptz NOT NULL DEFAULT now()
            )
            """
        )
    aplicadas = {fila[0] for fila in conexion.execute("SELECT nombre FROM migraciones_aplicadas")}
    nuevas: list[str] = []
    for archivo in sorted(DIR_MIGRACIONES.glob("*.sql")):
        if archivo.name in aplicadas:
            continue
        with conexion.transaction():
            conexion.execute(archivo.read_text(encoding="utf-8"))
            conexion.execute(
                "INSERT INTO migraciones_aplicadas (nombre) VALUES (%s)", (archivo.name,)
            )
        log.info("migración aplicada", extra={"migracion": archivo.name})
        nuevas.append(archivo.name)
    return nuevas
