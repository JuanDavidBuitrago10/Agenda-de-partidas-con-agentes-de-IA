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

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class DatabaseUnavailable(RuntimeError):
    """No se pudo conectar a Postgres."""


def connect(url: str) -> psycopg.Connection[tuple[object, ...]]:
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
        connection = psycopg.connect(url, autocommit=True)
    except psycopg.OperationalError as error:
        raise DatabaseUnavailable(
            f"No se pudo conectar a Postgres ({error}). ¿Está corriendo docker compose up -d?"
        ) from error
    # La extensión debe existir antes de registrar el tipo ``vector``.
    with connection.transaction():
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(connection)
    return connection


def _rename_legacy_tracking_table(connection: psycopg.Connection[tuple[object, ...]]) -> None:
    """Renames the Spanish-named tracking table of databases created before 003.

    It cannot be a migration: this table is what records which migrations ran.
    Without the rename, an existing database would look empty and 001 would run
    again (and fail, because its tables already exist).
    """
    # Looked up in the current schema only: an unqualified name follows the
    # search_path, and with "pruebas,public" it would find public's table and
    # treat the test schema as already renamed.
    row = connection.execute(
        "SELECT to_regclass(format('%I.migraciones_aplicadas', current_schema())) IS NOT NULL,"
        " to_regclass(format('%I.applied_migrations', current_schema())) IS NOT NULL"
    ).fetchone()
    if row is None or not row[0] or row[1]:
        return
    connection.execute("ALTER TABLE migraciones_aplicadas RENAME TO applied_migrations")
    connection.execute("ALTER TABLE applied_migrations RENAME COLUMN nombre TO name")
    connection.execute("ALTER TABLE applied_migrations RENAME COLUMN aplicada_en TO applied_at")
    log.info("tabla de migraciones renombrada a applied_migrations")


def apply_migrations(connection: psycopg.Connection[tuple[object, ...]]) -> list[str]:
    """Aplica las migraciones pendientes y devuelve sus nombres."""
    with connection.transaction():
        _rename_legacy_tracking_table(connection)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS applied_migrations (
                name      text PRIMARY KEY,
                applied_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )
    applied = {row[0] for row in connection.execute("SELECT name FROM applied_migrations")}
    new_names: list[str] = []
    for sql_file in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if sql_file.name in applied:
            continue
        with connection.transaction():
            connection.execute(sql_file.read_text(encoding="utf-8"))
            connection.execute(
                "INSERT INTO applied_migrations (name) VALUES (%s)", (sql_file.name,)
            )
        log.info("migración aplicada", extra={"migration": sql_file.name})
        new_names.append(sql_file.name)
    return new_names
