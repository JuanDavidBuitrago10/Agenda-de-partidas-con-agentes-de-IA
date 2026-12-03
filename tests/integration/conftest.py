"""Base de datos de pruebas.

Las pruebas marcadas ``db`` usan el Postgres real de ``QA_DATABASE_URL``, pero en
un **esquema aparte**, ``pruebas``, que se vacía antes de cada prueba. Las tablas
de desarrollo (esquema ``public``) nunca se tocan. Si Postgres no responde, se
saltan con un aviso en lugar de fallar.

Por qué un esquema y no una base aparte: el usuario de la aplicación no puede
crear bases ni conectarse a la base ``postgres`` (pg_hba.conf), pero sí crear
esquemas en la suya. ``search_path=pruebas,public`` hace que las tablas se creen
en ``pruebas`` y que la extensión pgvector (instalada en ``public``) se encuentre.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from tests.conftest import URL_BASE_CONFIGURADA

from qa_stories.config import Settings
from qa_stories.persistence.db import apply_migrations, connect
from qa_stories.preprocessing.speakers import OcrModel

ESQUEMA_PRUEBAS = "pruebas"


def url_de_pruebas(url: str) -> str:
    """La misma base, pero con ``pruebas`` primero en el ``search_path``."""
    return make_conninfo(url, options=f"-c search_path={ESQUEMA_PRUEBAS},public")


def reiniciar_esquema_de_pruebas(url_pruebas: str) -> None:
    """Deja vacío el esquema ``pruebas``. **Nunca** toca ``public`` (desarrollo).

    El nombre del esquema es una constante, no viene de la URL: así ningún
    cambio de configuración puede convertir esto en un borrado de la base real.
    """
    with psycopg.connect(url_pruebas, autocommit=True) as limpieza:
        limpieza.execute(f"DROP SCHEMA IF EXISTS {ESQUEMA_PRUEBAS} CASCADE")
        limpieza.execute(f"CREATE SCHEMA {ESQUEMA_PRUEBAS}")


@pytest.fixture(scope="session")
def url_pruebas() -> str:
    if not URL_BASE_CONFIGURADA:
        pytest.skip("QA_DATABASE_URL no está configurada en .env")
    pruebas = url_de_pruebas(URL_BASE_CONFIGURADA)
    try:
        with psycopg.connect(pruebas, autocommit=True, connect_timeout=3) as connection:
            connection.execute(f"CREATE SCHEMA IF NOT EXISTS {ESQUEMA_PRUEBAS}")
    except psycopg.OperationalError as error:
        pytest.skip(f"Postgres no disponible ({error}); corre docker compose up -d")
    return pruebas


@pytest.fixture
def connection(url_pruebas: str) -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    """Conexión al esquema de pruebas, vacío y migrado."""
    reiniciar_esquema_de_pruebas(url_pruebas)
    connection = connect(url_pruebas)
    apply_migrations(connection)
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def base_con_sim_2611(
    connection: psycopg.Connection[tuple[Any, ...]], tmp_path: Path, dir_sim_2611: Path
) -> Path:
    """Base de pruebas con sim-2611 guardada (salida de referencia, embeddings falsos).

    Devuelve la carpeta ``datos`` usada. La conexión es la de la fixture ``conexion``.
    """
    import json
    from zoneinfo import ZoneInfo

    from tests.unit.fake_clients import ScriptedModel
    from tests.unit.fake_embeddings import FakeEmbeddings
    from tests.unit.reference_output import reference_output

    from qa_stories import pipeline
    from qa_stories.ingestion.simulated import SimulatedSource

    data = tmp_path / "datos"
    pipeline.ingest(SimulatedSource(dir_sim_2611.parent), "sim-2611", data)
    pipeline.preprocess("sim-2611", data, ZoneInfo("UTC"))
    reply = json.dumps(reference_output(), ensure_ascii=False)
    pipeline.structure("sim-2611", data, ScriptedModel(reply), 2)
    pipeline.save("sim-2611", data, connection, FakeEmbeddings())
    return data


@pytest.fixture
def ocr_model() -> OcrModel:
    """The OCR model configured in .env; the test is skipped if it is not there."""
    config = Settings()
    if not (config.ocr_model and config.ocr_dictionary):
        pytest.skip("QA_MODELO_OCR o QA_DICCIONARIO_OCR sin configurar")
    model = OcrModel(recognizer=Path(config.ocr_model), dictionary=Path(config.ocr_dictionary))
    if not (model.recognizer.is_file() and model.dictionary.is_file()):
        pytest.skip("archivos del modelo OCR no descargados")
    return model
