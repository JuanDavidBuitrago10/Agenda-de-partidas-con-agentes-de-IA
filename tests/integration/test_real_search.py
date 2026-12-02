"""Criterio de la fase 4: "buscar devuelve fragmentos relevantes".

Usa el modelo de embeddings real (QA_MODELO_EMBEDDINGS, remoto vía OpenRouter;
gasta tokens) y Postgres en la base de pruebas. La salida del estructurador es la
de referencia, así que no se llama a ningún LLM.

    uv run pytest -m integration -k busqueda
"""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from tests.conftest import LLAVE_CONFIGURADA
from tests.unit.fake_clients import ScriptedModel
from tests.unit.reference_output import reference_output

from qa_stories import pipeline
from qa_stories.config import Configuracion
from qa_stories.ingestion.simulated import SimulatedSource
from qa_stories.persistence import repositories
from qa_stories.persistence.embeddings import RemoteEmbeddings

pytestmark = [pytest.mark.integration, pytest.mark.db]


@pytest.fixture(scope="module")
def embeddings() -> RemoteEmbeddings:
    # La fixture global anula la llave en el entorno: se pasa la del .env explícitamente.
    if not LLAVE_CONFIGURADA:
        pytest.skip("QA_OPENROUTER_API_KEY no está en .env")
    config = Configuracion(openrouter_api_key=LLAVE_CONFIGURADA)  # type: ignore[arg-type]
    return RemoteEmbeddings.from_config(config)


@pytest.mark.parametrize(
    ("question", "historia", "debe_contener"),
    [
        ("¿Cuál es el límite de filas del CSV?", "HU-21", "50.000"),
        ("¿Qué pasa si el usuario cancela en la ventana de Google?", "HU-20", "cancel"),
        ("¿Cuánto dura vigente el enlace para recuperar la contraseña?", "HU-18", "30 minutos"),
        ("mensajes de error más claros", None, "sin asignar"),
    ],
)
def test_buscar_devuelve_fragmentos_relevantes(
    connection: object,
    tmp_path: Path,
    dir_sim_2611: Path,
    embeddings: RemoteEmbeddings,
    question: str,
    historia: str | None,
    debe_contener: str,
) -> None:
    data = tmp_path / "datos"
    pipeline.ingerir(SimulatedSource(dir_sim_2611.parent), "sim-2611", data)
    pipeline.preprocesar("sim-2611", data, ZoneInfo("UTC"))
    respuesta = json.dumps(reference_output(), ensure_ascii=False)
    pipeline.structure("sim-2611", data, ScriptedModel(respuesta), 2)
    pipeline.guardar("sim-2611", data, connection, embeddings)  # type: ignore[arg-type]

    vector = embeddings.generate_query(question)
    results = repositories.search(connection, vector, embeddings.model, limit=5)  # type: ignore[arg-type]

    print(f"\n{question}")
    for r in results:
        print(f"  {r.distance:.3f} {r.story_id} {r.start_minute} {r.text[:70]}")

    assert results[0].story_id == historia
    assert any(debe_contener.lower() in r.text.lower() for r in results[:3])
