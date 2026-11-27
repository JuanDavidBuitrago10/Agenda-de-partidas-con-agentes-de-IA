"""Criterio de la fase 4: "buscar devuelve fragmentos relevantes".

Usa el modelo de embeddings real (QA_MODELO_EMBEDDINGS, local; la primera vez
se descarga) y Postgres en la base de pruebas. La salida del estructurador es la
de referencia, así que no se llama a ningún LLM.

    uv run pytest -m integracion -k busqueda
"""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from tests.unit.clientes_falsos import ClienteGuionado
from tests.unit.salida_referencia import salida_referencia

from qa_historias import pipeline
from qa_historias.config import Configuracion
from qa_historias.ingesta.simulada import FuenteSimulada
from qa_historias.persistencia import repositorios
from qa_historias.persistencia.embeddings import EmbeddingsLocales

pytestmark = [pytest.mark.integracion, pytest.mark.db]


@pytest.fixture(scope="module")
def embeddings() -> EmbeddingsLocales:
    # El .env se lee directo: la fixture global solo anula base y llave.
    return EmbeddingsLocales(Configuracion().requerir("modelo_embeddings"))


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
    embeddings: EmbeddingsLocales,
    pregunta: str,
    historia: str | None,
    debe_contener: str,
) -> None:
    datos = tmp_path / "datos"
    pipeline.ingerir(FuenteSimulada(dir_sim_2611.parent), "sim-2611", datos)
    pipeline.preprocesar("sim-2611", datos, ZoneInfo("UTC"))
    respuesta = json.dumps(salida_referencia(), ensure_ascii=False)
    pipeline.estructurar("sim-2611", datos, ClienteGuionado(respuesta), "m", 0.0, 1000)
    pipeline.guardar("sim-2611", datos, conexion, embeddings)  # type: ignore[arg-type]

    [vector] = embeddings.generar([pregunta])
    resultados = repositorios.buscar(conexion, vector, embeddings.modelo, limite=5)  # type: ignore[arg-type]

    print(f"\n{pregunta}")
    for r in resultados:
        print(f"  {r.distancia:.3f} {r.historia_id} {r.minuto_inicio} {r.texto[:70]}")

    assert resultados[0].historia_id == historia
    assert any(debe_contener.lower() in r.texto.lower() for r in resultados[:3])
