"""Base de datos de pruebas.

Las pruebas marcadas ``db`` usan Postgres real (el de docker compose), pero en
una base **aparte**, ``<base>_pruebas``, que se vacía antes de cada prueba. Nunca
tocan la base de desarrollo. Si Postgres no responde, se saltan con un aviso en
lugar de fallar.
"""

from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from tests.conftest import URL_BASE_CONFIGURADA

from qa_historias.persistencia.db import aplicar_migraciones, conectar


def _urls() -> tuple[str, str, str]:
    """(url de administración, url de pruebas, nombre de la base de pruebas)."""
    if not URL_BASE_CONFIGURADA:
        pytest.skip("QA_DATABASE_URL no está configurada en .env")
    datos = conninfo_to_dict(URL_BASE_CONFIGURADA)
    nombre = f"{datos.get('dbname', 'qa_historias')}_pruebas"
    admin = make_conninfo(URL_BASE_CONFIGURADA, dbname="postgres")
    pruebas = make_conninfo(URL_BASE_CONFIGURADA, dbname=nombre)
    return admin, pruebas, nombre


@pytest.fixture(scope="session")
def url_pruebas() -> str:
    admin, pruebas, nombre = _urls()
    try:
        with psycopg.connect(admin, autocommit=True, connect_timeout=3) as conexion:
            existe = conexion.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (nombre,)
            ).fetchone()
            if not existe:
                conexion.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(nombre)))
    except psycopg.OperationalError as error:
        pytest.skip(f"Postgres no disponible ({error}); corre docker compose up -d")
    return pruebas


@pytest.fixture
def conexion(url_pruebas: str) -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    """Conexión a una base de pruebas vacía y migrada."""
    with psycopg.connect(url_pruebas, autocommit=True) as limpieza:
        limpieza.execute("DROP SCHEMA public CASCADE")
        limpieza.execute("CREATE SCHEMA public")
    conexion = conectar(url_pruebas)
    aplicar_migraciones(conexion)
    try:
        yield conexion
    finally:
        conexion.close()
