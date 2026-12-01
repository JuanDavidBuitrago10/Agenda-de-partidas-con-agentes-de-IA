"""Criterio de la fase 4: "buscar devuelve fragmentos relevantes".

Usa el modelo de embeddings real (QA_MODELO_EMBEDDINGS, remoto vía OpenRouter;
gasta tokens) y Postgres en la base de pruebas. La salida del estructurador es la
de referencia, así que no se llama a ningún LLM.

    uv run pytest -m integracion -k busqueda
"""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from tests.conftest import LLAVE_CONFIGURADA
from tests.unit.clientes_falsos import ModeloGuionado
from tests.unit.salida_referencia import salida_referencia

from qa_historias import pipeline
from qa_historias.config import Configuracion
from qa_historias.ingesta.simulada import FuenteSimulada
from qa_historias.persistencia import repositorios
from qa_historias.persistencia.embeddings import EmbeddingsRemotos

pytestmark = [pytest.mark.integracion, pytest.mark.db]


@pytest.fixture(scope="module")
def embeddings() -> EmbeddingsRemotos:
    # La fixture global anula la llave en el entorno: se pasa la del .env explícitamente.
    if not LLAVE_CONFIGURADA:
        pytest.skip("QA_OPENROUTER_API_KEY no está en .env")
    config = Configuracion(openrouter_api_key=LLAVE_CONFIGURADA)  # type: ignore[arg-type]
    return EmbeddingsRemotos.desde_configuracion(config)


@pytest.mark.parametrize(
    ("pregunta", "historia", "debe_contener"),
    [
        ("¿Cuál es el límite de filas del CSV?", "HU-21", "50.000"),
        ("¿Qué pasa si el usuario cancela en la ventana de Google?", "HU-20", "cancel"),
        ("¿Cuánto dura vigente el enlace para recuperar la contraseña?", "HU-18", "30 minutos"),
        ("mensajes de error más claros", None, "sin asignar"),
    ],
)
def test_buscar_devuelve_fragmentos_relevantes(
    conexion: object,
    tmp_path: Path,
    dir_sim_2611: Path,
    embeddings: EmbeddingsRemotos,
    pregunta: str,
    historia: str | None,
    debe_contener: str,
) -> None:
    datos = tmp_path / "datos"
    pipeline.ingerir(FuenteSimulada(dir_sim_2611.parent), "sim-2611", datos)
    pipeline.preprocesar("sim-2611", datos, ZoneInfo("UTC"))
    respuesta = json.dumps(salida_referencia(), ensure_ascii=False)
    pipeline.estructurar("sim-2611", datos, ModeloGuionado(respuesta), 2)
    pipeline.guardar("sim-2611", datos, conexion, embeddings)  # type: ignore[arg-type]

    vector = embeddings.generar_consulta(pregunta)
    resultados = repositorios.buscar(conexion, vector, embeddings.modelo, limite=5)  # type: ignore[arg-type]

    print(f"\n{pregunta}")
    for r in resultados:
        print(f"  {r.distancia:.3f} {r.historia_id} {r.minuto_inicio} {r.texto[:70]}")

    assert resultados[0].historia_id == historia
    assert any(debe_contener.lower() in r.texto.lower() for r in resultados[:3])
